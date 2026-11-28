// Typed client for the FastAPI backend (proxied at /api by Vite in dev).

export type Endpoint = {
  provider: "ollama" | "openai" | "anthropic";
  base_url: string;
  model: string;
  api_key: string;
  max_concurrency: number;
  timeout_s: number;
  json_mode: boolean;
  num_ctx: number;
  think: boolean;
  keep_alive: string;
  effort: "low" | "medium" | "high";
  // Takes over when this endpoint fails (e.g. Claude API → local Ollama). Ignored for Memory.
  fallback: Endpoint | null;
};

export type Settings = {
  generator: Endpoint;
  executive: Endpoint;
  memory: Endpoint;
  judge: Endpoint;
  retrieval: Record<string, string | number>;
};

export type Project = {
  id: string;
  name: string;
  description: string;
  created_at: number;
  memory: { base_url: string | null; model: string | null; checkpoint_path: string | null };
  n_documents: number;
  n_words: number;
  n_groups: number;
  n_eval: number;
  synthesis: { n_final: number; by_step: Record<string, number>; n_chunks: number; n_groups: number } | null;
  n_model_runs: number;
};

export type Job = {
  id: string;
  project_id: string | null;
  kind: "synthesis" | "training" | "evaluation";
  status: "pending" | "running" | "completed" | "failed" | "cancelled" | "interrupted";
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  progress: Record<string, any>;
  result: any;
  error: string | null;
  config: Record<string, any>;
};

export type QA = { question: string; answer: string; step: string; entity?: string; chunk_id?: string };

export type MemoryReply = { question: string; answer: string; uncertain: boolean };

export type TraceStep = {
  stage: string;
  turn?: number;
  status?: string;
  reasoning?: string;
  memory?: MemoryReply[];
  candidates?: { name: string; rank: number }[];
  entity?: string;
  pivot?: { from: string | null; to: string };
  answer?: string;
  retrieved?: { chunk_id: string; title: string; gold: boolean }[];
  used_k?: number;
};

export type AskResult = {
  answer: string;
  trace: TraceStep[];
  memory_calls?: number;
  latency_s: number;
  correct?: boolean;
  judge_reason?: string;
};

export type MethodSummary = {
  label: string;
  n: number;
  accuracy_per_run: number[];
  mean: number | null;
  std: number;
  exact_match: number | null;
  avg_memory_calls: number | null;
  avg_latency_s: number | null;
};

export type EvalResultRow = {
  method: string;
  run: number;
  id: string;
  question: string;
  gold: string[];
  prediction: string;
  correct: boolean;
  em: boolean;
  judge_reason: string;
  error: string | null;
  memory_calls: number;
  trace: TraceStep[];
  latency_s: number;
};

export type Evaluation = {
  id: string;
  created_at: number;
  status: string;
  config: Record<string, any>;
  summary: Record<string, MethodSummary>;
  results?: EvalResultRow[];
  models?: Record<string, string>;
  fallback_models?: Record<string, string>;
  // Present only when a fallback answered some calls; those results mix two models.
  fallback_usage?: Record<string, { calls: number; fallback_calls: number }>;
  n_total?: number;
};

export type ModelRun = {
  run_id: string;
  config: Record<string, any>;
  status: Record<string, any>;
  checkpoints: string[];
  metrics: { step: number; epoch?: number; loss?: number; learning_rate?: number }[];
};

export type Meta = {
  methods: Record<string, string>;
  step_labels: Record<string, string>;
  defaults: Record<string, any>;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  meta: () => request<Meta>("/meta"),
  health: () => request<{ endpoints: Record<string, any>; memory_server: any }>("/health"),
  settings: () => request<Settings>("/settings"),
  saveSettings: (s: Settings) => request<Settings>("/settings", json("PUT", s)),

  projects: () => request<Project[]>("/projects"),
  project: (pid: string) => request<Project>(`/projects/${pid}`),
  createProject: (name: string, description = "") =>
    request<Project>("/projects", json("POST", { name, description })),
  deleteProject: (pid: string) => request(`/projects/${pid}`, { method: "DELETE" }),
  setProjectMemory: (pid: string, ref: { base_url: string | null; model: string | null }) =>
    request<Project>(`/projects/${pid}/memory`, json("PUT", ref)),

  documents: (pid: string, offset = 0, limit = 50, q = "") =>
    request<{ total: number; items: { id: string; title: string; n_words: number; preview: string }[] }>(
      `/projects/${pid}/documents?offset=${offset}&limit=${limit}&q=${encodeURIComponent(q)}`,
    ),
  uploadDocuments: (pid: string, files: FileList) => {
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    return request<{ added: number }>(`/projects/${pid}/documents`, { method: "POST", body: fd });
  },
  deleteDocument: (pid: string, docId: string) =>
    request(`/projects/${pid}/documents/${encodeURIComponent(docId)}`, { method: "DELETE" }),
  importMusique: (pid: string, body: Record<string, unknown>) =>
    request<Project>(`/projects/${pid}/import/musique`, json("POST", body)),
  chunkPreview: (pid: string, w: number, o: number) =>
    request<{ n_chunks: number; max_words: number; multi_chunk_docs: number }>(
      `/projects/${pid}/chunks/preview?window_words=${w}&overlap_words=${o}`,
    ),
  evalSet: (pid: string) =>
    request<{ id: string; question: string; answers: string[]; supporting_doc_ids: string[] }[]>(
      `/projects/${pid}/eval-set`,
    ),
  uploadEvalSet: (pid: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<{ n_eval: number }>(`/projects/${pid}/eval-set`, { method: "POST", body: fd });
  },

  startSynthesis: (pid: string, cfg: Record<string, unknown>) =>
    request<Job>(`/projects/${pid}/synthesis`, json("POST", cfg)),
  synthesis: (pid: string) => request<{ stats: any; config: any; n_cached_chunks: number }>(`/projects/${pid}/synthesis`),
  qa: (pid: string, step: string, q: string, offset: number, limit = 50) =>
    request<{ total: number; items: QA[] }>(
      `/projects/${pid}/qa?offset=${offset}&limit=${limit}&q=${encodeURIComponent(q)}${step ? `&step=${step}` : ""}`,
    ),

  startTraining: (pid: string, cfg: Record<string, unknown>) =>
    request<Job>(`/projects/${pid}/training`, json("POST", cfg)),
  models: (pid: string) => request<ModelRun[]>(`/projects/${pid}/models`),
  modelLog: (pid: string, runId: string) => request<{ log: string }>(`/projects/${pid}/models/${runId}/log`),

  memoryServer: () => request<any>("/memory-server"),
  startMemoryServer: (body: { checkpoint: string; port: number; project_id?: string }) =>
    request<any>("/memory-server/start", json("POST", body)),
  stopMemoryServer: () => request<any>("/memory-server/stop", { method: "POST" }),
  probeMemory: (pid: string, question: string) =>
    request<MemoryReply>(`/projects/${pid}/memory/query`, json("POST", { question })),

  ask: (pid: string, body: Record<string, unknown>) => request<AskResult>(`/projects/${pid}/ask`, json("POST", body)),

  startEvaluation: (pid: string, cfg: Record<string, unknown>) =>
    request<Job>(`/projects/${pid}/evaluations`, json("POST", cfg)),
  evaluations: (pid: string) => request<Evaluation[]>(`/projects/${pid}/evaluations`),
  evaluation: (pid: string, eid: string) => request<Evaluation>(`/projects/${pid}/evaluations/${eid}`),
  deleteEvaluation: (pid: string, eid: string) => request(`/projects/${pid}/evaluations/${eid}`, { method: "DELETE" }),

  jobs: (projectId?: string) => request<Job[]>(`/jobs${projectId ? `?project_id=${projectId}` : ""}`),
  job: (jid: string) => request<Job>(`/jobs/${jid}`),
  cancelJob: (jid: string) => request(`/jobs/${jid}/cancel`, { method: "POST" }),
};

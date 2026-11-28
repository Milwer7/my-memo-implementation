import { useEffect, useState } from "react";
import { api, MemoryReply, ModelRun, Project } from "../api";
import { Card, ErrorBox, Field, JobBanner, NumberInput, Progress } from "../components/ui";
import { isActive, useLoad, useProjectJob } from "../hooks";

export default function TrainingTab({ project, onChange }: { project: Project; onChange: () => void }) {
  const pid = project.id;
  const meta = useLoad(api.meta, []);
  const runs = useLoad(() => api.models(pid), [pid]);
  const server = useLoad(api.memoryServer, []);
  const [cfg, setCfg] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [port, setPort] = useState(8001);
  const [probe, setProbe] = useState("");
  const [probeOut, setProbeOut] = useState<MemoryReply | null>(null);
  const [manual, setManual] = useState({ base_url: project.memory.base_url ?? "", model: project.memory.model ?? "" });
  const { job, track } = useProjectJob(pid, "training", () => runs.reload());

  // live-refresh runs (loss curves) while training
  useEffect(() => {
    if (!isActive(job)) return;
    const t = setInterval(runs.reload, 5000);
    return () => clearInterval(t);
  }, [job?.status]);

  useEffect(() => {
    if (!server.data?.running) return;
    const t = setInterval(server.reload, 4000);
    return () => clearInterval(t);
  }, [server.data?.running]);

  const config = cfg ?? meta.data?.defaults.training;
  if (!config) return <p>Loading…</p>;
  const set = (patch: Record<string, any>) => setCfg({ ...config, ...patch });

  const wrap = async (fn: () => Promise<unknown>) => {
    setError(null);
    try {
      await fn();
    } catch (e) {
      setError(String(e));
    }
  };

  const serve = (checkpoint: string) =>
    wrap(async () => {
      await api.startMemoryServer({ checkpoint, port, project_id: pid });
      server.reload();
      onChange();
    });

  const p = job?.progress ?? {};

  return (
    <div className="stack">
      <ErrorBox error={error} />
      <Card
        title="Train the Memory model (SFT, answer-only loss)"
        actions={
          <button
            className="btn"
            disabled={isActive(job) || !project.synthesis}
            onClick={() => wrap(async () => track(await api.startTraining(pid, config)))}
          >
            {isActive(job) ? "Training…" : "Start training"}
          </button>
        }
      >
        <p className="muted small">
          Paper: Qwen2.5-14B full SFT on 8×H100, lr 2e-5, 3 epochs, constant schedule with 5% warmup. On one RTX 5090,
          full SFT of a ~1.5B model fits (the paper's own 1.5B ablation reaches ~80–90% of the 14B score). With “free GPU”
          on, the Ollama models are unloaded and the memory server is stopped first.
        </p>
        <div className="form">
          <Field label="Base model (HF id or path)">
            <input value={config.base_model} onChange={(e) => set({ base_model: e.target.value })} />
          </Field>
          <Field label="Epochs">
            <NumberInput value={config.epochs} step={0.5} onChange={(v) => set({ epochs: v ?? 3 })} />
          </Field>
          <Field label="LR (empty = 2e-5 full / 2e-4 LoRA)">
            <NumberInput value={config.lr} step={0.00001} allowEmpty onChange={(v) => set({ lr: v })} />
          </Field>
          <Field label="Effective batch">
            <NumberInput value={config.effective_batch} onChange={(v) => set({ effective_batch: v ?? 256 })} />
          </Field>
          <Field label="Micro batch">
            <NumberInput value={config.micro_batch} onChange={(v) => set({ micro_batch: v ?? 32 })} />
          </Field>
          <Field label="Max length (tokens)">
            <NumberInput value={config.max_len} onChange={(v) => set({ max_len: v ?? 1024 })} />
          </Field>
          <Field label="Attention">
            <select value={config.attn} onChange={(e) => set({ attn: e.target.value })}>
              <option value="sdpa">sdpa</option>
              <option value="flash_attention_2">flash_attention_2</option>
              <option value="eager">eager</option>
            </select>
          </Field>
          <Field label="Max samples (empty = all)">
            <NumberInput value={config.max_samples} allowEmpty onChange={(v) => set({ max_samples: v })} />
          </Field>
          <label className="check">
            <input type="checkbox" checked={config.lora} onChange={(e) => set({ lora: e.target.checked })} /> LoRA
            (rank {config.lora_rank}) instead of full SFT
          </label>
          <label className="check">
            <input type="checkbox" checked={config.free_gpu} onChange={(e) => set({ free_gpu: e.target.checked })} /> Free
            the GPU first
          </label>
        </div>
        <JobBanner job={job}>
          {p.max_steps > 0 && (
            <div>
              <div className="small muted">
                {p.state} · epoch {Number(p.epoch ?? 0).toFixed(2)}
              </div>
              <Progress value={p.step ?? 0} max={p.max_steps} />
            </div>
          )}
        </JobBanner>
      </Card>

      <Card
        title="Memory server"
        actions={
          server.data?.running && (
            <button className="btn ghost" onClick={() => wrap(async () => (await api.stopMemoryServer(), server.reload()))}>
              Stop
            </button>
          )
        }
      >
        <div className="row wrap">
          <span className={`dot ${server.data?.running ? "ok" : "bad"}`} />
          <span>{server.data?.running ? `serving ${server.data.checkpoint} at ${server.data.base_url}` : "not running"}</span>
          <Field label="port">
            <NumberInput value={port} onChange={(v) => setPort(v ?? 8001)} />
          </Field>
        </div>
        {server.data?.log && (
          <details>
            <summary>Server log</summary>
            <pre className="log">{server.data.log}</pre>
          </details>
        )}
        <details>
          <summary>Use an external memory endpoint instead (e.g. vLLM)</summary>
          <div className="form">
            <Field label="Base URL">
              <input value={manual.base_url} onChange={(e) => setManual({ ...manual, base_url: e.target.value })} />
            </Field>
            <Field label="Model">
              <input value={manual.model} onChange={(e) => setManual({ ...manual, model: e.target.value })} />
            </Field>
            <button
              className="btn ghost"
              onClick={() =>
                wrap(async () => {
                  await api.setProjectMemory(pid, { base_url: manual.base_url || null, model: manual.model || null });
                  onChange();
                })
              }
            >
              Save
            </button>
          </div>
        </details>
        <div className="row">
          <input
            className="grow"
            placeholder="Probe the memory model with a question…"
            value={probe}
            onChange={(e) => setProbe(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && probe && wrap(async () => setProbeOut(await api.probeMemory(pid, probe)))}
          />
          <button
            className="btn ghost"
            disabled={!probe}
            onClick={() => wrap(async () => setProbeOut(await api.probeMemory(pid, probe)))}
          >
            Ask memory
          </button>
        </div>
        {probeOut && (
          <div className={`qa ${probeOut.uncertain ? "uncertain" : ""}`}>
            <span className="tag">M</span> {probeOut.answer}
          </div>
        )}
      </Card>

      {runs.data?.length ? (
        runs.data
          .slice()
          .reverse()
          .map((r) => <RunCard key={r.run_id} run={r} pid={pid} onServe={serve} active={server.data?.checkpoint} />)
      ) : (
        <p className="muted">No training runs yet.</p>
      )}
    </div>
  );
}

function RunCard({
  run,
  pid,
  onServe,
  active,
}: {
  run: ModelRun;
  pid: string;
  onServe: (ckpt: string) => void;
  active?: string;
}) {
  const [log, setLog] = useState<string | null>(null);
  const losses = run.metrics.filter((m) => m.loss != null) as { step: number; loss: number; epoch?: number }[];
  return (
    <Card
      title={
        <span>
          {run.run_id} <span className="muted small">{run.config.base_model}</span>
        </span>
      }
      actions={
        <button className="btn ghost small" onClick={async () => setLog((await api.modelLog(pid, run.run_id)).log)}>
          Log
        </button>
      }
    >
      <div className="row wrap small muted">
        <span>state: {run.status.state ?? "?"}</span>
        <span>epochs: {run.config.epochs}</span>
        <span>{run.config.lora ? "LoRA" : "full SFT"}</span>
        {losses.length > 0 && <span>last loss: {losses[losses.length - 1].loss.toFixed(4)}</span>}
      </div>
      {losses.length > 1 && <LossChart points={losses} />}
      <div className="stack-sm">
        {run.checkpoints.map((c) => (
          <div key={c} className="row space">
            <span className="mono small">{c.split("/").slice(-1)[0]}</span>
            <button className="btn small" disabled={active === c} onClick={() => onServe(c)}>
              {active === c ? "Serving" : "Serve as memory"}
            </button>
          </div>
        ))}
      </div>
      {log != null && <pre className="log">{log || "(empty)"}</pre>}
    </Card>
  );
}

function LossChart({ points }: { points: { step: number; loss: number }[] }) {
  const W = 640;
  const H = 160;
  const pad = 32;
  const xs = points.map((p) => p.step);
  const ys = points.map((p) => p.loss);
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const sx = (x: number) => pad + ((x - x0) / Math.max(1e-9, x1 - x0)) * (W - 2 * pad);
  const sy = (y: number) => H - pad + 8 - ((y - y0) / Math.max(1e-9, y1 - y0)) * (H - 2 * pad);
  const d = points.map((p, i) => `${i ? "L" : "M"}${sx(p.step).toFixed(1)},${sy(p.loss).toFixed(1)}`).join(" ");
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="training loss">
      <line x1={pad} y1={H - pad + 8} x2={W - pad} y2={H - pad + 8} className="axis" />
      <text x={pad} y={14} className="axis-label">
        loss {y1.toFixed(3)}
      </text>
      <text x={pad} y={H - 4} className="axis-label">
        min {y0.toFixed(3)} · step {x0}–{x1}
      </text>
      <path d={d} className="line" />
    </svg>
  );
}

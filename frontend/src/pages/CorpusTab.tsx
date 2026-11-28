import { useState } from "react";
import { api, Project } from "../api";
import { Card, ErrorBox, Field, NumberInput, Stat } from "../components/ui";
import { useLoad } from "../hooks";

export default function CorpusTab({ project, onChange }: { project: Project; onChange: () => void }) {
  const pid = project.id;
  const [q, setQ] = useState("");
  const [offset, setOffset] = useState(0);
  const docs = useLoad(() => api.documents(pid, offset, 25, q), [pid, offset, q]);
  const evalSet = useLoad(() => api.evalSet(pid), [pid]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mq, setMq] = useState({
    source: "bdsaglam/musique",
    config: "answerable",
    split: "validation",
    n_questions: 100,
    negatives_ratio: 1,
    seed: 0,
  });

  const run = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label);
    setError(null);
    try {
      await fn();
      docs.reload();
      evalSet.reload();
      onChange();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="stack">
      <div className="stats">
        <Stat label="documents" value={project.n_documents} />
        <Stat label="words" value={project.n_words.toLocaleString()} />
        <Stat label="document groups" value={project.n_groups} hint="Used by Step 5 cross-document synthesis" />
        <Stat label="eval questions" value={project.n_eval} />
      </div>
      <ErrorBox error={error} />
      <div className="grid2">
        <Card title="Upload documents">
          <p className="muted small">
            <code>.txt</code>/<code>.md</code> → one document each. <code>.jsonl</code> → one document per line:{" "}
            <code>{`{"id", "title", "text"}`}</code>. Long documents are chunked into sliding windows (6,400 words, 10%
            overlap) and their chunks form a group. Without groups, small documents are auto-grouped by BM25 similarity.
          </p>
          <input
            type="file"
            multiple
            accept=".txt,.md,.jsonl"
            disabled={!!busy}
            onChange={(e) => e.target.files && run("upload", () => api.uploadDocuments(pid, e.target.files!))}
          />
        </Card>
        <Card title="Import MuSiQue (paper setup)">
          <p className="muted small">
            Samples questions; adds their supporting paragraphs plus an equal number of distractors (ratio 1×N, as in the
            paper). Each question becomes a group, and the questions become the eval set. This needs <code>datasets</code>{" "}
            installed, or a path to the official <code>musique_ans_v1.0_dev.jsonl</code>.
          </p>
          <div className="form">
            <Field label="HF dataset or local .jsonl">
              <input value={mq.source} onChange={(e) => setMq({ ...mq, source: e.target.value })} />
            </Field>
            <Field label="Config">
              <input value={mq.config} onChange={(e) => setMq({ ...mq, config: e.target.value })} />
            </Field>
            <Field label="Split">
              <input value={mq.split} onChange={(e) => setMq({ ...mq, split: e.target.value })} />
            </Field>
            <Field label="# questions" hint="Paper: 1,000. Start with ~100 on one GPU.">
              <NumberInput value={mq.n_questions} min={1} onChange={(v) => setMq({ ...mq, n_questions: v ?? 100 })} />
            </Field>
            <Field label="negatives ratio">
              <NumberInput value={mq.negatives_ratio} step={0.5} min={0} onChange={(v) => setMq({ ...mq, negatives_ratio: v ?? 1 })} />
            </Field>
            <Field label="seed">
              <NumberInput value={mq.seed} onChange={(v) => setMq({ ...mq, seed: v ?? 0 })} />
            </Field>
          </div>
          <button
            className="btn"
            disabled={!!busy}
            onClick={() =>
              confirm("This replaces the project's documents, groups and eval set. Continue?") &&
              run("musique", () => api.importMusique(pid, { ...mq, config: mq.config || null, replace: true }))
            }
          >
            {busy === "musique" ? "Importing…" : "Import"}
          </button>
        </Card>
      </div>

      <Card
        title={`Documents (${docs.data?.total ?? 0})`}
        actions={
          <input
            placeholder="Search…"
            value={q}
            onChange={(e) => {
              setOffset(0);
              setQ(e.target.value);
            }}
          />
        }
      >
        <table className="table">
          <thead>
            <tr>
              <th>Title</th>
              <th>Words</th>
              <th>Preview</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {docs.data?.items.map((d) => (
              <tr key={d.id}>
                <td>
                  <div>{d.title || <span className="muted">untitled</span>}</div>
                  <div className="muted small mono">{d.id}</div>
                </td>
                <td>{d.n_words}</td>
                <td className="small">{d.preview}</td>
                <td>
                  <button className="btn ghost small" onClick={() => run("delete", () => api.deleteDocument(pid, d.id))}>
                    ✕
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <Pager offset={offset} limit={25} total={docs.data?.total ?? 0} onChange={setOffset} />
      </Card>

      <Card
        title={`Evaluation set (${evalSet.data?.length ?? 0})`}
        actions={
          <label className="btn ghost small">
            Upload .jsonl
            <input
              type="file"
              accept=".jsonl"
              hidden
              onChange={(e) => e.target.files?.[0] && run("eval", () => api.uploadEvalSet(pid, e.target.files![0]))}
            />
          </label>
        }
      >
        <p className="muted small">
          One JSON per line: <code>{`{"id", "question", "answer" | "answers": [...], "supporting_doc_ids": [...]}`}</code>.
          Supporting ids are only used by the Perfect Retrieval upper bound.
        </p>
        <table className="table">
          <tbody>
            {evalSet.data?.slice(0, 10).map((it) => (
              <tr key={it.id}>
                <td>{it.question}</td>
                <td className="muted">{it.answers.join(" | ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

export function Pager({
  offset,
  limit,
  total,
  onChange,
}: {
  offset: number;
  limit: number;
  total: number;
  onChange: (o: number) => void;
}) {
  if (total <= limit) return null;
  return (
    <div className="row pager">
      <button className="btn ghost small" disabled={offset === 0} onClick={() => onChange(Math.max(0, offset - limit))}>
        ← Prev
      </button>
      <span className="muted small">
        {offset + 1}–{Math.min(total, offset + limit)} of {total}
      </span>
      <button className="btn ghost small" disabled={offset + limit >= total} onClick={() => onChange(offset + limit)}>
        Next →
      </button>
    </div>
  );
}

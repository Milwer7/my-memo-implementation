import { Fragment, useMemo, useState } from "react";
import { api, Evaluation, EvalResultRow, MethodSummary, Project } from "../api";
import { Card, ErrorBox, Field, JobBanner, NumberInput, Progress, Trace, fmtDate, fmtPct } from "../components/ui";
import { isActive, useLoad, useProjectJob } from "../hooks";

// Paper Tab. 2 (MuSiQue, Qwen2.5-32B-Instruct Executive), shown as a reference point.
const PAPER_MUSIQUE: Record<string, number> = { perfect: 62.83, bm25: 20.0, dense: 37.47, memo: 48.3 };

export default function EvaluationTab({ project }: { project: Project }) {
  const pid = project.id;
  const meta = useLoad(api.meta, []);
  const list = useLoad(() => api.evaluations(pid), [pid]);
  const [selected, setSelected] = useState<string | null>(null);
  const detail = useLoad(() => (selected ? api.evaluation(pid, selected) : Promise.resolve(null)), [pid, selected]);
  const [cfg, setCfg] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { job, track } = useProjectJob(pid, "evaluation", (j) => {
    list.reload();
    if (j.result?.id) setSelected(j.result.id);
  });

  const config = cfg ?? meta.data?.defaults.evaluation;
  if (!config || !meta.data) return <p>Loading…</p>;
  const set = (patch: Record<string, any>) => setCfg({ ...config, ...patch });
  const toggle = (m: string) =>
    set({ methods: config.methods.includes(m) ? config.methods.filter((x: string) => x !== m) : [...config.methods, m] });

  const start = async () => {
    setError(null);
    try {
      track(await api.startEvaluation(pid, config));
    } catch (e) {
      setError(String(e));
    }
  };

  return (
    <div className="stack">
      <Card
        title="Run an evaluation"
        actions={
          <button className="btn" onClick={start} disabled={isActive(job) || !project.n_eval || !config.methods.length}>
            {isActive(job) ? "Running…" : "Start"}
          </button>
        }
      >
        <div className="toggles">
          {Object.entries(meta.data.methods).map(([k, v]) => (
            <label key={k} className="check">
              <input type="checkbox" checked={config.methods.includes(k)} onChange={() => toggle(k)} />
              {v}
            </label>
          ))}
        </div>
        <div className="form">
          <Field label="Runs" hint="Paper: 3 runs, mean ± std">
            <NumberInput value={config.n_runs} min={1} onChange={(v) => set({ n_runs: v ?? 1 })} />
          </Field>
          <Field label="Question limit (empty = all)">
            <NumberInput value={config.limit} allowEmpty onChange={(v) => set({ limit: v })} />
          </Field>
          <Field label="Concurrent questions">
            <NumberInput value={config.concurrency} min={1} onChange={(v) => set({ concurrency: v ?? 4 })} />
          </Field>
          <Field label="Stage 2 budget">
            <NumberInput
              value={config.protocol.stage2_budget}
              onChange={(v) => set({ protocol: { ...config.protocol, stage2_budget: v ?? 7 } })}
            />
          </Field>
          <Field label="Stage 3 budget">
            <NumberInput
              value={config.protocol.stage3_budget}
              onChange={(v) => set({ protocol: { ...config.protocol, stage3_budget: v ?? 8 } })}
            />
          </Field>
          <Field label="Unstructured budget">
            <NumberInput
              value={config.protocol.unstructured_budget}
              onChange={(v) => set({ protocol: { ...config.protocol, unstructured_budget: v ?? 15 } })}
            />
          </Field>
        </div>
        <p className="muted small">
          MeMo methods use the project's Memory model ({project.memory.model ?? "global default"}). Each MeMo question costs
          roughly 10–20 Executive calls and 20–60 Memory calls, so start with a question limit.
        </p>
        <ErrorBox error={error} />
        <JobBanner job={job}>
          {job && job.progress?.total > 0 && (
            <>
              <Progress value={job.progress.done} max={job.progress.total} />
              {job.progress.summary && <SummaryTable summary={job.progress.summary} compact />}
            </>
          )}
        </JobBanner>
      </Card>

      <Card title="Past evaluations">
        <table className="table">
          <thead>
            <tr>
              <th>When</th>
              <th>Status</th>
              <th>Results</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {list.data?.map((e) => (
              <tr key={e.id} className={selected === e.id ? "selected" : ""}>
                <td className="small">{fmtDate(e.created_at)}</td>
                <td>
                  <span className="badge">{e.status}</span>
                </td>
                <td className="small">
                  {Object.entries(e.summary ?? {}).map(([m, s]) => (
                    <span key={m} className="chip">
                      {m}: {fmtPct(s.mean)}
                    </span>
                  ))}
                </td>
                <td className="row">
                  <button className="btn ghost small" onClick={() => setSelected(e.id)}>
                    Open
                  </button>
                  <button
                    className="btn ghost small"
                    onClick={async () => {
                      if (!confirm("Delete this evaluation?")) return;
                      await api.deleteEvaluation(pid, e.id);
                      if (selected === e.id) setSelected(null);
                      list.reload();
                    }}
                  >
                    ✕
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>

      {detail.data && <EvalDetail ev={detail.data} />}
    </div>
  );
}

function SummaryTable({ summary, compact }: { summary: Record<string, MethodSummary>; compact?: boolean }) {
  return (
    <table className="table">
      <thead>
        <tr>
          <th>Method</th>
          <th>Accuracy (judge)</th>
          {!compact && <th>Per run</th>}
          <th>Exact match</th>
          <th>n</th>
          {!compact && <th>Avg memory calls</th>}
          {!compact && <th>Avg latency</th>}
          {!compact && <th title="MuSiQue, Qwen2.5-32B Executive, 14B Memory">Paper (MuSiQue)</th>}
        </tr>
      </thead>
      <tbody>
        {Object.entries(summary).map(([m, s]) => (
          <tr key={m}>
            <td>{s.label}</td>
            <td>
              <strong>{fmtPct(s.mean)}</strong>
              {s.accuracy_per_run.length > 1 && <span className="muted"> ± {s.std.toFixed(2)}</span>}
            </td>
            {!compact && <td className="small muted">{s.accuracy_per_run.map((a) => a.toFixed(1)).join(", ")}</td>}
            <td>{fmtPct(s.exact_match)}</td>
            <td>{s.n}</td>
            {!compact && <td>{s.avg_memory_calls?.toFixed(1) ?? "–"}</td>}
            {!compact && <td>{s.avg_latency_s != null ? `${s.avg_latency_s.toFixed(1)}s` : "–"}</td>}
            {!compact && <td className="muted">{PAPER_MUSIQUE[m] != null ? fmtPct(PAPER_MUSIQUE[m], 2) : "–"}</td>}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function AccuracyBars({ summary }: { summary: Record<string, MethodSummary> }) {
  const rows = Object.entries(summary).filter(([, s]) => s.mean != null);
  return (
    <div className="bars">
      {rows.map(([m, s]) => (
        <div key={m} className="bar-row">
          <span className="bar-label">{s.label}</span>
          <div className="bar-track">
            <div className={`bar-fill ${m.startsWith("memo") ? "accent" : ""}`} style={{ width: `${s.mean}%` }} />
            {s.std > 0 && (
              <div
                className="bar-err"
                style={{ left: `${Math.max(0, s.mean! - s.std)}%`, width: `${Math.min(100, 2 * s.std)}%` }}
              />
            )}
          </div>
          <span className="bar-value">{fmtPct(s.mean)}</span>
        </div>
      ))}
    </div>
  );
}

function EvalDetail({ ev }: { ev: Evaluation }) {
  const [method, setMethod] = useState("");
  const [filter, setFilter] = useState<"all" | "correct" | "wrong">("all");
  const [open, setOpen] = useState<number | null>(null);
  const rows = useMemo(
    () =>
      (ev.results ?? []).filter(
        (r) =>
          (!method || r.method === method) &&
          (filter === "all" || (filter === "correct" ? r.correct : !r.correct)),
      ).sort((a, b) => a.method.localeCompare(b.method) || a.id.localeCompare(b.id) || a.run - b.run),
    [ev, method, filter],
  );

  return (
    <Card
      title={`Evaluation ${ev.id}`}
      actions={
        <span className="muted small">
          {ev.models && Object.entries(ev.models).map(([k, v]) => `${k}: ${v}`).join(" · ")}
        </span>
      }
    >
      {ev.fallback_usage && (
        <p className="warn-text small">
          Fallback used:{" "}
          {Object.entries(ev.fallback_usage)
            .map(([role, u]) => `${role} ${u.fallback_calls}/${u.calls} calls via ${ev.fallback_models?.[role] ?? "fallback"}`)
            .join(" · ")}
          . These results mix two models, so they are not directly comparable with a single-model run.
        </p>
      )}
      <AccuracyBars summary={ev.summary} />
      <SummaryTable summary={ev.summary} />
      <div className="row">
        <select value={method} onChange={(e) => setMethod(e.target.value)}>
          <option value="">all methods</option>
          {Object.keys(ev.summary).map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
        <select value={filter} onChange={(e) => setFilter(e.target.value as typeof filter)}>
          <option value="all">all</option>
          <option value="correct">correct</option>
          <option value="wrong">incorrect</option>
        </select>
        <span className="muted small">{rows.length} rows</span>
      </div>
      <table className="table">
        <thead>
          <tr>
            <th />
            <th>Method</th>
            <th>Question</th>
            <th>Gold</th>
            <th>Prediction</th>
          </tr>
        </thead>
        <tbody>
          {rows.slice(0, 300).map((r: EvalResultRow, i) => (
            <Fragment key={`${r.method}-${r.run}-${r.id}`}>
              <tr className="clickable" onClick={() => setOpen(open === i ? null : i)}>
                <td>
                  <span className={`dot ${r.correct ? "ok" : "bad"}`} title={r.judge_reason} />
                </td>
                <td className="small">
                  {r.method}
                  {ev.config.n_runs > 1 ? ` #${r.run}` : ""}
                </td>
                <td>{r.question}</td>
                <td className="muted small">{r.gold.join(" | ")}</td>
                <td>{r.error ? <span className="error small">{r.error}</span> : r.prediction}</td>
              </tr>
              {open === i && (
                <tr>
                  <td colSpan={5}>
                    <p className="muted small">
                      Judge: {r.judge_reason} · {r.latency_s}s · {r.memory_calls} memory calls
                    </p>
                    <Trace trace={r.trace} />
                  </td>
                </tr>
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

import { useState } from "react";
import { api, Project } from "../api";
import { Card, ErrorBox, Field, JobBanner, NumberInput, Progress, Stat } from "../components/ui";
import { isActive, useLoad, useProjectJob } from "../hooks";
import { Pager } from "./CorpusTab";

const STEP_TOGGLES: [string, string][] = [
  ["s1a_direct", "1a · Direct extraction"],
  ["s1b_indirect", "1b · Indirect extraction"],
  ["s2_consolidate", "2 · Consolidation"],
  ["s3_verify", "3 · Verification & rewriting"],
  ["s4_entities", "4 · Entity surfacing"],
  ["s5_cross", "5 · Cross-document synthesis"],
];

const STEP_NAMES: Record<string, string> = {
  "1a": "1a direct",
  "1b": "1b indirect",
  "2": "2 consolidated",
  "4": "4 entity surfacing",
  "5c": "5 converging clues",
  "5p": "5 parallel properties",
};

export default function SynthesisTab({ project, onChange }: { project: Project; onChange: () => void }) {
  const pid = project.id;
  const meta = useLoad(api.meta, []);
  const status = useLoad(() => api.synthesis(pid), [pid]);
  const [cfg, setCfg] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [step, setStep] = useState("");
  const [q, setQ] = useState("");
  const [offset, setOffset] = useState(0);
  const qa = useLoad(() => api.qa(pid, step, q, offset), [pid, step, q, offset]);
  const { job, track } = useProjectJob(pid, "synthesis", () => {
    status.reload();
    qa.reload();
    onChange();
  });

  const config = cfg ?? status.data?.config ?? meta.data?.defaults.synthesis;
  if (!config) return <p>Loading…</p>;
  const set = (patch: Record<string, any>) => setCfg({ ...config, ...patch });

  const start = async () => {
    setError(null);
    try {
      track(await api.startSynthesis(pid, config));
    } catch (e) {
      setError(String(e));
    }
  };

  const p = job?.progress ?? {};
  const stats = status.data?.stats;

  return (
    <div className="stack">
      <Card
        title="Reflection QA synthesis (Algorithm 1)"
        actions={
          <button className="btn" onClick={start} disabled={isActive(job) || project.n_documents === 0}>
            {isActive(job) ? "Running…" : stats ? "Re-run / resume" : "Start synthesis"}
          </button>
        }
      >
        <p className="muted small">
          Results are cached per chunk and per cross-document pair, so you can re-run to resume after an interruption.
          Changing step toggles regenerates the affected chunks. Turn steps off to reproduce the leave-one-out ablation
          (paper App. E).
        </p>
        <div className="toggles">
          {STEP_TOGGLES.map(([k, label]) => (
            <label key={k} className="check">
              <input
                type="checkbox"
                checked={config.steps[k]}
                onChange={(e) => set({ steps: { ...config.steps, [k]: e.target.checked } })}
              />
              {label}
            </label>
          ))}
        </div>
        <details>
          <summary>Advanced</summary>
          <div className="form">
            {(
              [
                ["window_words", "chunk window (words)"],
                ["overlap_words", "chunk overlap (words)"],
                ["max_pairs_direct", "max direct pairs / chunk"],
                ["max_pairs_indirect", "max indirect pairs / chunk"],
                ["max_pairs_merge", "max merged pairs / batch"],
                ["verify_batch", "verification batch"],
                ["entity_batch", "entity batch"],
                ["pairs_per_entity", "pairs per entity"],
                ["cross_pairs_per_set", "Step-5 pairs per chunk"],
                ["cross_max_pairs", "Step-5 max pairs / call"],
                ["auto_group_size", "auto-group size"],
                ["chunk_concurrency", "chunk concurrency"],
                ["temperature", "temperature"],
                ["max_tokens", "max tokens"],
              ] as const
            ).map(([k, label]) => (
              <Field key={k} label={label}>
                <NumberInput value={config[k]} step={k === "temperature" ? 0.1 : 1} onChange={(v) => set({ [k]: v })} />
              </Field>
            ))}
            <Field label="max groups (empty = all)">
              <NumberInput value={config.max_groups} allowEmpty onChange={(v) => set({ max_groups: v })} />
            </Field>
            <Field label="Step-5 mode" hint="pairwise: every chunk pair in a group (O(C²), as in the paper)">
              <select value={config.cross_mode} onChange={(e) => set({ cross_mode: e.target.value })}>
                <option value="pairwise">pairwise</option>
                <option value="group">whole group</option>
              </select>
            </Field>
          </div>
        </details>
        <ErrorBox error={error} />
        <JobBanner job={job}>
          {job && (
            <div className="stack-sm">
              <div className="small muted">phase: {p.phase ?? "–"}</div>
              {p.chunks_total > 0 && (
                <div>
                  <div className="small">Steps 1–4 (chunks)</div>
                  <Progress value={p.chunks_done ?? 0} max={p.chunks_total} />
                </div>
              )}
              {p.groups_total > 0 && (p.phase === "cross" || p.phase === "done") && (
                <div>
                  <div className="small">Step 5 (cross-document jobs)</div>
                  <Progress value={p.groups_done ?? 0} max={p.groups_total} />
                </div>
              )}
              {p.counts && (
                <div className="row wrap small">
                  {Object.entries(p.counts).map(([k, v]) => (
                    <span key={k} className="chip">
                      {k}: {String(v)}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </JobBanner>
      </Card>

      {stats && (
        <Card title="Q_final">
          <div className="stats">
            <Stat label="reflection QA pairs" value={stats.n_final.toLocaleString()} />
            <Stat label="chunks" value={stats.n_chunks} />
            <Stat label="groups" value={stats.n_groups} />
            <Stat label="cross-doc jobs" value={stats.n_cross_jobs} />
            {stats.generator_usage && (
              <Stat label="generator calls" value={stats.generator_usage.calls.toLocaleString()} />
            )}
            {stats.generator_usage?.fallback_calls > 0 && (
              <Stat label="via fallback" value={stats.generator_usage.fallback_calls.toLocaleString()} />
            )}
          </div>
          <StepBars byStep={stats.by_step} />
        </Card>
      )}

      <Card
        title={`Browse QA (${qa.data?.total ?? 0})`}
        actions={
          <>
            <select
              value={step}
              onChange={(e) => {
                setOffset(0);
                setStep(e.target.value);
              }}
            >
              <option value="">all steps</option>
              {Object.entries(STEP_NAMES).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
            <input
              placeholder="Search…"
              value={q}
              onChange={(e) => {
                setOffset(0);
                setQ(e.target.value);
              }}
            />
          </>
        }
      >
        <table className="table">
          <thead>
            <tr>
              <th>Step</th>
              <th>Question</th>
              <th>Answer</th>
            </tr>
          </thead>
          <tbody>
            {qa.data?.items.map((r, i) => (
              <tr key={i}>
                <td>
                  <span className="chip">{r.step}</span>
                </td>
                <td>{r.question}</td>
                <td className="muted">{r.answer}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <Pager offset={offset} limit={50} total={qa.data?.total ?? 0} onChange={setOffset} />
      </Card>
    </div>
  );
}

function StepBars({ byStep }: { byStep: Record<string, number> }) {
  const entries = Object.entries(byStep).sort();
  const max = Math.max(1, ...entries.map(([, v]) => v));
  return (
    <div className="bars">
      {entries.map(([k, v]) => (
        <div key={k} className="bar-row">
          <span className="bar-label">{STEP_NAMES[k] ?? k}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(100 * v) / max}%` }} />
          </div>
          <span className="bar-value">{v.toLocaleString()}</span>
        </div>
      ))}
    </div>
  );
}

import { ReactNode, useState } from "react";
import { api, Job, TraceStep } from "../api";
import { isActive } from "../hooks";

export function Card({ title, actions, children }: { title?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <section className="card">
      {(title || actions) && (
        <header className="card-head">
          <h3>{title}</h3>
          <div className="row">{actions}</div>
        </header>
      )}
      {children}
    </section>
  );
}

export function ErrorBox({ error }: { error: string | null | undefined }) {
  return error ? <div className="error">{error}</div> : null;
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="stat" title={hint}>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
    </div>
  );
}

export function Progress({ value, max }: { value: number; max: number }) {
  const pct = max > 0 ? Math.min(100, (100 * value) / max) : 0;
  return (
    <div className="progress" role="progressbar" aria-valuenow={pct}>
      <div className="progress-bar" style={{ width: `${pct}%` }} />
      <span>
        {value}/{max} ({pct.toFixed(0)}%)
      </span>
    </div>
  );
}

const statusClass: Record<string, string> = {
  running: "badge info",
  pending: "badge info",
  completed: "badge ok",
  failed: "badge bad",
  cancelled: "badge",
  interrupted: "badge warn",
};

export function JobBanner({ job, children }: { job: Job | null; children?: ReactNode }) {
  if (!job) return null;
  const elapsed = ((job.finished_at ?? Date.now() / 1000) - (job.started_at ?? job.created_at)) / 60;
  return (
    <div className="job">
      <div className="row space">
        <div className="row">
          <span className={statusClass[job.status]}>{job.status}</span>
          <span className="muted">
            {job.kind} · {job.id} · {elapsed.toFixed(1)} min
          </span>
        </div>
        {isActive(job) && (
          <button className="btn ghost" onClick={() => api.cancelJob(job.id)}>
            Cancel
          </button>
        )}
      </div>
      {job.error && <div className="error">{job.error}</div>}
      {children}
    </div>
  );
}

export function Field({ label, children, hint }: { label: string; children: ReactNode; hint?: string }) {
  return (
    <label className="field" title={hint}>
      <span>{label}</span>
      {children}
    </label>
  );
}

export function NumberInput({
  value,
  onChange,
  step,
  min,
  allowEmpty,
}: {
  value: number | null;
  onChange: (v: number | null) => void;
  step?: number;
  min?: number;
  allowEmpty?: boolean;
}) {
  return (
    <input
      type="number"
      value={value ?? ""}
      step={step}
      min={min}
      onChange={(e) => {
        const v = e.target.value;
        if (v === "" && allowEmpty) onChange(null);
        else if (v !== "") onChange(Number(v));
      }}
    />
  );
}

const STAGE_NAMES: Record<string, string> = {
  grounding: "Stage 1 · Grounding",
  entity: "Stage 2 · Entity identification",
  entity_fallback: "Stage 2 · Best-candidate fallback",
  seek: "Stage 3 · Answer seeking",
  final: "Final synthesis",
  unstructured: "Unstructured turn",
  no_context: "No context",
  bm25: "BM25 retrieval",
  dense: "Dense retrieval",
  perfect: "Perfect retrieval",
};

export function Trace({ trace }: { trace: TraceStep[] }) {
  return (
    <ol className="trace">
      {trace.map((t, i) => (
        <TraceItem key={i} t={t} />
      ))}
    </ol>
  );
}

function TraceItem({ t }: { t: TraceStep }) {
  const [open, setOpen] = useState(t.stage !== "grounding");
  return (
    <li className={`trace-step stage-${t.stage}`}>
      <div className="row space clickable" onClick={() => setOpen(!open)}>
        <strong>
          {STAGE_NAMES[t.stage] ?? t.stage}
          {t.turn ? ` · turn ${t.turn}` : ""}
        </strong>
        <span className="row">
          {t.status && <span className="badge">{t.status}</span>}
          {t.memory && t.memory.length > 0 && <span className="muted">{t.memory.length} memory calls</span>}
          <span className="muted">{open ? "▾" : "▸"}</span>
        </span>
      </div>
      {open && (
        <div className="trace-body">
          {t.reasoning && <p className="muted small">{t.reasoning}</p>}
          {t.candidates && t.candidates.length > 0 && (
            <p className="small">
              Candidates:{" "}
              {t.candidates.map((c) => (
                <span key={c.name} className="chip">
                  #{c.rank} {c.name}
                </span>
              ))}
            </p>
          )}
          {t.entity && <p className="small">Best candidate: {t.entity}</p>}
          {t.pivot && (
            <p className="small warn-text">
              Entity pivot: {t.pivot.from ?? "∅"} → {t.pivot.to}
            </p>
          )}
          {t.memory?.map((m, i) => (
            <div key={i} className={`qa ${m.uncertain ? "uncertain" : ""}`}>
              <div>
                <span className="tag">Q</span> {m.question}
              </div>
              <div>
                <span className="tag">M</span> {m.answer}
              </div>
            </div>
          ))}
          {t.retrieved && (
            <p className="small">
              Retrieved (used top-{t.used_k}):{" "}
              {t.retrieved.map((r) => (
                <span key={r.chunk_id} className={`chip ${r.gold ? "chip-ok" : ""}`}>
                  {r.title || r.chunk_id}
                </span>
              ))}
            </p>
          )}
          {t.answer && (
            <p>
              <strong>Answer:</strong> {t.answer}
            </p>
          )}
        </div>
      )}
    </li>
  );
}

export const fmtPct = (v: number | null | undefined, digits = 1) => (v == null ? "–" : `${v.toFixed(digits)}%`);
export const fmtDate = (ts: number) => new Date(ts * 1000).toLocaleString();

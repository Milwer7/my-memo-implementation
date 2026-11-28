import { useState } from "react";
import { api, Endpoint, Settings } from "../api";
import { Card, ErrorBox, Field, NumberInput } from "../components/ui";
import { useLoad } from "../hooks";

type Role = keyof Omit<Settings, "retrieval">;

const ROLES: { key: Role; title: string; hint: string }[] = [
  { key: "generator", title: "Generator", hint: "Builds the reflection QA dataset (paper: Qwen2.5-32B-Instruct)." },
  { key: "executive", title: "Executive", hint: "Frozen reasoning model that queries the Memory model." },
  { key: "memory", title: "Memory (default)", hint: "Default memory endpoint; projects can override it." },
  { key: "judge", title: "Judge", hint: "Binary correctness judge for evaluations." },
];

const OLLAMA_URL = "http://localhost:11434";
const ANTHROPIC_URL = "https://api.anthropic.com";
const LOCAL_MODEL = "qwen3.8:27b";
const CLAUDE_MODEL = "claude-haiku-5-5";

// Switching provider resets the URL and model to that provider's defaults.
function withProvider(ep: Endpoint, provider: Endpoint["provider"]): Partial<Endpoint> {
  if (provider === "anthropic") return { provider, base_url: ANTHROPIC_URL, model: CLAUDE_MODEL };
  if (provider === "ollama") return { provider, base_url: OLLAMA_URL, model: LOCAL_MODEL };
  return { provider, base_url: ep.provider === "openai" ? ep.base_url : "http://localhost:8000/v1" };
}

function localFallback(ep: Endpoint): Endpoint {
  return { ...ep, provider: "ollama", base_url: OLLAMA_URL, model: LOCAL_MODEL, effort: "low", fallback: null };
}

function Health({ h, model }: { h: any; model: string }) {
  if (!h) return null;
  if (!h.ok) return <p className="error small">{h.error}</p>;
  if (!h.model_available)
    return <p className="warn-text small">Endpoint reachable, but “{model}” is not in its model list.</p>;
  return null;
}

function EndpointFields({
  ep,
  id,
  servedModels,
  onChange,
}: {
  ep: Endpoint;
  id: string;
  servedModels: string[];
  onChange: (patch: Partial<Endpoint>) => void;
}) {
  return (
    <div className="form">
      <Field label="Provider">
        <select value={ep.provider} onChange={(e) => onChange(withProvider(ep, e.target.value as Endpoint["provider"]))}>
          <option value="ollama">Ollama (native API)</option>
          <option value="openai">OpenAI-compatible</option>
          <option value="anthropic">Claude API (Anthropic)</option>
        </select>
      </Field>
      <Field label="Base URL">
        <input value={ep.base_url} onChange={(e) => onChange({ base_url: e.target.value })} />
      </Field>
      <Field label="Model">
        <input value={ep.model} onChange={(e) => onChange({ model: e.target.value })} list={`models-${id}`} />
        <datalist id={`models-${id}`}>
          {servedModels.map((m) => (
            <option key={m} value={m} />
          ))}
        </datalist>
      </Field>
      <Field label="Max concurrency" hint="Keep ≤ OLLAMA_NUM_PARALLEL for Ollama; mind your rate limit for the Claude API">
        <NumberInput value={ep.max_concurrency} min={1} onChange={(v) => onChange({ max_concurrency: v ?? 1 })} />
      </Field>
      {ep.provider === "ollama" && (
        <>
          <Field label="num_ctx" hint="Ollama context window per request">
            <NumberInput value={ep.num_ctx} step={1024} onChange={(v) => onChange({ num_ctx: v ?? 8192 })} />
          </Field>
          <Field label="Thinking">
            <select value={String(ep.think)} onChange={(e) => onChange({ think: e.target.value === "true" })}>
              <option value="false">off (faster, cleaner JSON)</option>
              <option value="true">on</option>
            </select>
          </Field>
        </>
      )}
      {ep.provider === "anthropic" && (
        <Field label="Effort" hint="How much Claude thinks before answering; higher costs more tokens">
          <select value={ep.effort} onChange={(e) => onChange({ effort: e.target.value as Endpoint["effort"] })}>
            <option value="low">low (cheapest)</option>
            <option value="medium">medium</option>
            <option value="high">high</option>
          </select>
        </Field>
      )}
      <Field label="JSON mode">
        <select value={String(ep.json_mode)} onChange={(e) => onChange({ json_mode: e.target.value === "true" })}>
          <option value="true">on</option>
          <option value="false">off</option>
        </select>
      </Field>
    </div>
  );
}

export default function SettingsPage() {
  const settings = useLoad(api.settings, []);
  const health = useLoad(api.health, []);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!settings.data) return <div className="page">{settings.error ?? "Loading…"}</div>;
  const s = settings.data;

  const setEp = (key: Role, patch: Partial<Endpoint>) => settings.setData({ ...s, [key]: { ...s[key], ...patch } });

  const setFallback = (key: Role, patch: Partial<Endpoint> | null) => {
    const current = s[key].fallback;
    setEp(key, { fallback: patch === null ? null : { ...(current ?? localFallback(s[key])), ...patch } });
  };

  const save = async () => {
    try {
      settings.setData(await api.saveSettings(s));
      setSaved("Saved.");
      setError(null);
      health.reload();
      setTimeout(() => setSaved(null), 2000);
    } catch (e) {
      setError(String(e));
    }
  };

  const useForAll = (src: Role) => {
    const ep = s[src];
    settings.setData({ ...s, generator: { ...ep }, executive: { ...ep }, judge: { ...ep } });
  };

  return (
    <div className="page">
      <div className="row space">
        <h1>Settings &amp; models</h1>
        <div className="row">
          {saved && <span className="ok-text">{saved}</span>}
          <button className="btn" onClick={save}>
            Save
          </button>
        </div>
      </div>
      <ErrorBox error={error} />
      <div className="grid2">
        {ROLES.map(({ key, title, hint }) => {
          const ep = s[key];
          const h = health.data?.endpoints?.[key];
          const fb = ep.fallback;
          return (
            <Card
              key={key}
              title={
                <span className="row">
                  <span className={`dot ${h?.ok ? (h.model_available ? "ok" : "warn") : "bad"}`} />
                  {title}
                </span>
              }
              actions={
                key !== "memory" && (
                  <button className="btn ghost small" onClick={() => useForAll(key)} title="Copy to Generator/Executive/Judge">
                    Use for all big roles
                  </button>
                )
              }
            >
              <p className="muted small">{hint}</p>
              <EndpointFields
                ep={ep}
                id={key}
                servedModels={h?.served_models ?? []}
                onChange={(patch) => setEp(key, patch)}
              />
              {ep.provider === "anthropic" && (
                <p className="muted small">
                  The API key is read from the <code>ANTHROPIC_API_KEY</code> environment variable of the backend.
                </p>
              )}
              <Health h={h} model={ep.model} />

              {key !== "memory" && (
                <>
                  <label className="row small">
                    <input
                      type="checkbox"
                      checked={fb !== null}
                      onChange={(e) => setFallback(key, e.target.checked ? {} : null)}
                    />
                    Fall back to another endpoint when this one fails
                  </label>
                  {fb && (
                    <>
                      <p className="muted small">
                        <span className={`dot ${h?.fallback?.ok ? (h.fallback.model_available ? "ok" : "warn") : "bad"}`} />{" "}
                        Fallback (used on errors, rate limits or refusals)
                      </p>
                      <EndpointFields
                        ep={fb}
                        id={`${key}-fallback`}
                        servedModels={h?.fallback?.served_models ?? []}
                        onChange={(patch) => setFallback(key, patch)}
                      />
                      <Health h={h?.fallback} model={fb.model} />
                    </>
                  )}
                </>
              )}
            </Card>
          );
        })}
      </div>
      <Card title="Retrieval baselines">
        <div className="form">
          {Object.entries(s.retrieval).map(([k, v]) => (
            <Field key={k} label={k}>
              <input
                value={String(v)}
                onChange={(e) =>
                  settings.setData({
                    ...s,
                    retrieval: { ...s.retrieval, [k]: typeof v === "number" ? Number(e.target.value) : e.target.value },
                  })
                }
              />
            </Field>
          ))}
        </div>
      </Card>
    </div>
  );
}

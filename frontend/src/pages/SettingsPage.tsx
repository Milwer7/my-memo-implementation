import { useState } from "react";
import { api, Endpoint, Settings } from "../api";
import { Card, ErrorBox, Field, NumberInput } from "../components/ui";
import { useLoad } from "../hooks";

const ROLES: { key: keyof Omit<Settings, "retrieval">; title: string; hint: string }[] = [
  { key: "generator", title: "Generator", hint: "Builds the reflection QA dataset (paper: Qwen2.5-32B-Instruct)." },
  { key: "executive", title: "Executive", hint: "Frozen reasoning model that queries the Memory model." },
  { key: "memory", title: "Memory (default)", hint: "Fallback memory endpoint; projects can override it." },
  { key: "judge", title: "Judge", hint: "Binary correctness judge for evaluations." },
];

export default function SettingsPage() {
  const settings = useLoad(api.settings, []);
  const health = useLoad(api.health, []);
  const [saved, setSaved] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  if (!settings.data) return <div className="page">{settings.error ?? "Loading…"}</div>;
  const s = settings.data;

  const setEp = (key: keyof Omit<Settings, "retrieval">, patch: Partial<Endpoint>) =>
    settings.setData({ ...s, [key]: { ...s[key], ...patch } });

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

  const useForAll = (src: keyof Omit<Settings, "retrieval">) => {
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
              <div className="form">
                <Field label="Provider">
                  <select value={ep.provider} onChange={(e) => setEp(key, { provider: e.target.value as Endpoint["provider"] })}>
                    <option value="ollama">Ollama (native API)</option>
                    <option value="openai">OpenAI-compatible</option>
                  </select>
                </Field>
                <Field label="Base URL">
                  <input value={ep.base_url} onChange={(e) => setEp(key, { base_url: e.target.value })} />
                </Field>
                <Field label="Model">
                  <input value={ep.model} onChange={(e) => setEp(key, { model: e.target.value })} list={`models-${key}`} />
                  <datalist id={`models-${key}`}>
                    {(h?.served_models ?? []).map((m: string) => (
                      <option key={m} value={m} />
                    ))}
                  </datalist>
                </Field>
                <Field label="Max concurrency" hint="Keep ≤ OLLAMA_NUM_PARALLEL for Ollama">
                  <NumberInput value={ep.max_concurrency} min={1} onChange={(v) => setEp(key, { max_concurrency: v ?? 1 })} />
                </Field>
                {ep.provider === "ollama" && (
                  <>
                    <Field label="num_ctx" hint="Ollama context window per request">
                      <NumberInput value={ep.num_ctx} step={1024} onChange={(v) => setEp(key, { num_ctx: v ?? 8192 })} />
                    </Field>
                    <Field label="Thinking">
                      <select value={String(ep.think)} onChange={(e) => setEp(key, { think: e.target.value === "true" })}>
                        <option value="false">off (faster, cleaner JSON)</option>
                        <option value="true">on</option>
                      </select>
                    </Field>
                  </>
                )}
                <Field label="JSON mode">
                  <select value={String(ep.json_mode)} onChange={(e) => setEp(key, { json_mode: e.target.value === "true" })}>
                    <option value="true">on</option>
                    <option value="false">off</option>
                  </select>
                </Field>
              </div>
              {h && !h.ok && <p className="error small">{h.error}</p>}
              {h?.ok && !h.model_available && (
                <p className="warn-text small">Endpoint reachable, but “{ep.model}” is not in its model list.</p>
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

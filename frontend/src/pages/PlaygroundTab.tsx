import { useState } from "react";
import { api, AskResult, Project } from "../api";
import { Card, ErrorBox, Field, NumberInput, Trace } from "../components/ui";
import { useLoad } from "../hooks";

export default function PlaygroundTab({ project }: { project: Project }) {
  const pid = project.id;
  const meta = useLoad(api.meta, []);
  const evalSet = useLoad(() => api.evalSet(pid), [pid]);
  const [question, setQuestion] = useState("");
  const [gold, setGold] = useState("");
  const [method, setMethod] = useState("memo");
  const [proto, setProto] = useState<Record<string, any> | null>(null);
  const [result, setResult] = useState<AskResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const protocol = proto ?? meta.data?.defaults.protocol;

  const ask = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(
        await api.ask(pid, {
          question,
          method,
          protocol,
          gold: gold ? gold.split("|").map((s) => s.trim()).filter(Boolean) : [],
        }),
      );
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const pickRandom = () => {
    const items = evalSet.data ?? [];
    if (!items.length) return;
    const it = items[Math.floor(Math.random() * items.length)];
    setQuestion(it.question);
    setGold(it.answers.join(" | "));
  };

  return (
    <div className="stack">
      <Card
        title="Ask"
        actions={
          evalSet.data?.length ? (
            <button className="btn ghost small" onClick={pickRandom}>
              Random eval question
            </button>
          ) : null
        }
      >
        <textarea rows={3} value={question} placeholder="Ask something about the corpus…" onChange={(e) => setQuestion(e.target.value)} />
        <div className="form">
          <Field label="Method">
            <select value={method} onChange={(e) => setMethod(e.target.value)}>
              {Object.entries(meta.data?.methods ?? {}).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Gold answer(s), | separated (optional)">
            <input value={gold} onChange={(e) => setGold(e.target.value)} />
          </Field>
        </div>
        {protocol && method.startsWith("memo") && (
          <details>
            <summary>Protocol budgets &amp; temperatures</summary>
            <div className="form">
              {Object.entries(protocol)
                .filter(([, v]) => typeof v === "number")
                .map(([k, v]) => (
                  <Field key={k} label={k}>
                    <NumberInput
                      value={v as number}
                      step={k.startsWith("t_") ? 0.1 : 1}
                      onChange={(nv) => setProto({ ...protocol, [k]: nv })}
                    />
                  </Field>
                ))}
            </div>
          </details>
        )}
        <button className="btn" disabled={!question || busy} onClick={ask}>
          {busy ? "Thinking…" : "Ask"}
        </button>
        <ErrorBox error={error} />
      </Card>

      {result && (
        <Card
          title={
            <span className="row">
              Answer
              {result.correct != null && (
                <span className={`badge ${result.correct ? "ok" : "bad"}`}>{result.correct ? "correct" : "incorrect"}</span>
              )}
            </span>
          }
          actions={
            <span className="muted small">
              {result.latency_s}s{result.memory_calls ? ` · ${result.memory_calls} memory calls` : ""}
            </span>
          }
        >
          <p className="answer">{result.answer || <span className="muted">(empty)</span>}</p>
          {result.judge_reason && <p className="muted small">Judge: {result.judge_reason}</p>}
          <Trace trace={result.trace} />
        </Card>
      )}
    </div>
  );
}

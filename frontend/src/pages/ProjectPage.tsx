import { NavLink, Navigate, Route, Routes, useNavigate, useParams } from "react-router-dom";
import { api } from "../api";
import { useLoad } from "../hooks";
import CorpusTab from "./CorpusTab";
import SynthesisTab from "./SynthesisTab";
import TrainingTab from "./TrainingTab";
import PlaygroundTab from "./PlaygroundTab";
import EvaluationTab from "./EvaluationTab";

const TABS = [
  ["corpus", "1 · Corpus"],
  ["synthesis", "2 · Synthesis"],
  ["training", "3 · Memory model"],
  ["playground", "4 · Playground"],
  ["evaluation", "5 · Evaluation"],
] as const;

export default function ProjectPage({ onChange }: { onChange: () => void }) {
  const { pid = "" } = useParams();
  const navigate = useNavigate();
  const { data: project, error, reload } = useLoad(() => api.project(pid), [pid]);

  if (error) return <div className="page error">{error}</div>;
  if (!project) return <div className="page">Loading…</div>;

  const refresh = () => {
    reload();
    onChange();
  };

  const remove = async () => {
    if (!confirm(`Delete project “${project.name}” and all its data?`)) return;
    await api.deleteProject(pid);
    onChange();
    navigate("/");
  };

  return (
    <div className="page">
      <div className="row space">
        <div>
          <h1>{project.name}</h1>
          <p className="muted small">
            {project.n_documents} documents · {project.n_words.toLocaleString()} words · {project.n_groups} groups ·{" "}
            {project.n_eval} eval questions · memory: {project.memory.model ?? "default"}
          </p>
        </div>
        <button className="btn ghost danger" onClick={remove}>
          Delete
        </button>
      </div>
      <nav className="tabs">
        {TABS.map(([key, label]) => (
          <NavLink key={key} to={key}>
            {label}
          </NavLink>
        ))}
      </nav>
      <Routes>
        <Route index element={<Navigate to="corpus" replace />} />
        <Route path="corpus" element={<CorpusTab project={project} onChange={refresh} />} />
        <Route path="synthesis" element={<SynthesisTab project={project} onChange={refresh} />} />
        <Route path="training" element={<TrainingTab project={project} onChange={refresh} />} />
        <Route path="playground" element={<PlaygroundTab project={project} />} />
        <Route path="evaluation" element={<EvaluationTab project={project} />} />
      </Routes>
    </div>
  );
}

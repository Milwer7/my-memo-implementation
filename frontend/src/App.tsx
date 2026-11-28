import { useEffect, useState } from "react";
import { NavLink, Route, Routes, useNavigate } from "react-router-dom";
import { api, Project } from "./api";
import ProjectPage from "./pages/ProjectPage";
import SettingsPage from "./pages/SettingsPage";
import HomePage from "./pages/HomePage";

export default function App() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [health, setHealth] = useState<Record<string, any> | null>(null);
  const navigate = useNavigate();

  const loadProjects = () => api.projects().then(setProjects).catch(() => setProjects([]));

  useEffect(() => {
    loadProjects();
    const check = () => api.health().then((h) => setHealth(h.endpoints)).catch(() => setHealth(null));
    check();
    const t = setInterval(check, 15000);
    return () => clearInterval(t);
  }, []);

  const create = async () => {
    const name = prompt("Project name", "MuSiQue-100");
    if (!name) return;
    const p = await api.createProject(name);
    await loadProjects();
    navigate(`/projects/${p.id}`);
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <span className="logo">M</span>
          <div>
            <div className="brand-name">MeMo Lab</div>
            <div className="muted small">Memory as a Model</div>
          </div>
        </div>
        <div className="row space side-head">
          <span className="muted small">PROJECTS</span>
          <button className="btn ghost small" onClick={create}>
            + New
          </button>
        </div>
        <nav className="side-nav">
          {projects.map((p) => (
            <NavLink key={p.id} to={`/projects/${p.id}`}>
              <div>{p.name}</div>
              <div className="muted small">
                {p.n_documents} docs · {p.synthesis?.n_final ?? 0} QA
              </div>
            </NavLink>
          ))}
          {projects.length === 0 && <p className="muted small">No projects yet.</p>}
        </nav>
        <div className="side-foot">
          <NavLink to="/settings">⚙ Settings &amp; models</NavLink>
          <div className="health">
            {(["generator", "executive", "memory", "judge"] as const).map((r) => (
              <span key={r} className="row small" title={health?.[r]?.error ?? health?.[r]?.served_models?.join(", ")}>
                <span className={`dot ${health?.[r]?.ok ? (health[r].model_available ? "ok" : "warn") : "bad"}`} />
                {r}
              </span>
            ))}
          </div>
        </div>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/" element={<HomePage onCreate={create} />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/projects/:pid/*" element={<ProjectPage onChange={loadProjects} />} />
        </Routes>
      </main>
    </div>
  );
}

import { Card } from "../components/ui";

export default function HomePage({ onCreate }: { onCreate: () => void }) {
  return (
    <div className="page narrow">
      <h1>MeMo: Memory as a Model</h1>
      <p className="lead">
        A local implementation of <a href="https://arxiv.org/abs/2605.15156">arXiv:2605.15156</a>. New knowledge is
        distilled into a small <strong>Memory</strong> model, and a frozen <strong>Executive</strong> LLM queries it
        through a structured multi-turn protocol. No retrieval index is used at inference time.
      </p>
      <Card title="Workflow">
        <ol className="steps">
          <li>
            <strong>Corpus</strong>: upload documents, or import a MuSiQue subset (evidence + distractor paragraphs,
            question groups and an eval set).
          </li>
          <li>
            <strong>Synthesis</strong>: the Generator turns the corpus into reflection QA pairs: direct and indirect
            extraction, consolidation, verification, entity surfacing and cross-document synthesis.
          </li>
          <li>
            <strong>Training</strong>: fine-tune the Memory model on the reflections (answer-only loss), then serve a
            checkpoint.
          </li>
          <li>
            <strong>Playground</strong>: ask questions and inspect the grounding → entity identification → answer-seeking
            trace.
          </li>
          <li>
            <strong>Evaluation</strong>: compare MeMo against no-context, BM25, dense and perfect-retrieval baselines
            with an LLM judge.
          </li>
        </ol>
        <button className="btn" onClick={onCreate}>
          Create a project
        </button>
      </Card>
    </div>
  );
}

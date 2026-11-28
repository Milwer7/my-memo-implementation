import json

import httpx
import pytest

from memo.config import EndpointConfig, RetrievalConfig
from memo.corpus import ChunkingConfig, CorpusIndex, Document, EvalItem, auto_group, chunk_document
from memo.evaluate import EvalConfig, Evaluator, exact_match
from memo.llm import LangChainChatModel, build_chat_model, chat_json, parse_json
from memo.protocol import MemoProtocol, ProtocolConfig, is_uncertain
from memo.storage import read_jsonl
from memo.synthesis import SynthesisConfig, SynthesisPipeline

from .fakes import FakeLLM

DOCS = [
    Document(
        id="d1", title="Eiffel Tower", text="The Eiffel Tower is in Paris. It was built by Gustave Eiffel's company."
    ),
    Document(id="d2", title="Paris", text="Paris is the capital of France and hosts the Louvre."),
    Document(id="d3", title="Gustave Eiffel", text="Gustave Eiffel was a French engineer born in Dijon."),
]


def test_chunking_sliding_window():
    doc = Document(id="long", text=" ".join(f"w{i}" for i in range(250)))
    chunks = chunk_document(doc, ChunkingConfig(window_words=100, overlap_words=10))
    assert [len(c.text.split()) for c in chunks] == [100, 100, 70]
    assert chunks[1].text.split()[0] == "w90"  # 10-word overlap
    assert chunk_document(DOCS[0])[0].text == DOCS[0].text


def test_chunk_groups_include_long_docs_and_labels():
    long = Document(id="long", text=" ".join(["x"] * 250))
    idx = CorpusIndex(DOCS + [long], ChunkingConfig(100, 10))
    groups = idx.chunk_groups([["d1", "d2"]])
    assert ["long#0", "long#1", "long#2"] in groups
    assert ["d1#0", "d2#0"] in groups
    assert auto_group(DOCS, 2)


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('<think>hmm {"no": 1}</think> Sure: {"a": [1,2,],}') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        parse_json("no json here")


async def test_synthesis_end_to_end(tmp_path):
    gen = FakeLLM()
    events = []
    pipe = SynthesisPipeline(gen, SynthesisConfig(), tmp_path, events.append)
    stats = await pipe.run(DOCS, [["d1", "d2", "d3"]])
    rows = list(read_jsonl(tmp_path / "qa_final.jsonl"))
    steps = {r["step"] for r in rows}
    assert {"4", "5c", "5p"} <= steps
    assert stats["n_final"] == len(rows)
    assert all(len(r["question"]) >= 8 for r in rows)
    assert len({r["question"].lower() for r in rows}) == len(rows)  # deduplicated
    assert events[-1]["phase"] == "done"
    # pairwise cross-doc synthesis on a group of 3 -> 3 jobs
    assert stats["n_cross_jobs"] == 3

    # resume: everything is cached, so no new generator calls
    n = len(gen.calls)
    await SynthesisPipeline(gen, SynthesisConfig(), tmp_path).run(DOCS, [["d1", "d2", "d3"]])
    assert len(gen.calls) == n


async def test_synthesis_leave_one_out(tmp_path):
    cfg = SynthesisConfig()
    cfg.steps.s5_cross = False
    cfg.steps.s3_verify = False
    stats = await SynthesisPipeline(FakeLLM(), cfg, tmp_path).run(DOCS, [["d1", "d2", "d3"]])
    assert not any(s.startswith("5") for s in stats["by_step"])


async def test_structured_protocol_helpers():
    proto = MemoProtocol(FakeLLM(), FakeLLM())
    out = await proto.answer("Who designed the tower in the capital of France?")
    stages = [t["stage"] for t in out["trace"]]
    assert stages[0] == "grounding" and stages[-1] == "final"
    assert "entity" in stages and "seek" in stages
    assert out["answer"] == "Gustave Eiffel"
    entity_turn = next(t for t in out["trace"] if t["stage"] == "entity")
    assert any(m["uncertain"] for m in entity_turn["memory"])  # streak tracker input


@pytest.mark.parametrize("mode", ["single", "unstructured"])
async def test_other_protocols(mode):
    out = await MemoProtocol(FakeLLM(), FakeLLM(), ProtocolConfig(mode=mode)).answer("Who built it?")
    assert out["answer"] == "Gustave Eiffel"


def test_uncertainty_and_em():
    assert is_uncertain("I don't know.") and not is_uncertain("Paris")
    assert exact_match("The Paris.", ["paris"])


async def test_evaluator(tmp_path):
    items = [
        EvalItem(
            id="q1", question="Who built the Eiffel Tower?", answers=["Gustave Eiffel"], supporting_doc_ids=["d1"]
        ),
        EvalItem(id="q2", question="What is the capital of France?", answers=["Paris"], supporting_doc_ids=["d2"]),
    ]
    llm = FakeLLM()
    ev = Evaluator(
        llm, llm, llm, DOCS, RetrievalConfig(), EvalConfig(methods=["memo", "bm25", "no_context", "perfect"], n_runs=2)
    )
    doc = await ev.run(items, tmp_path / "e.json", {"id": "e"})
    s = doc["summary"]
    assert s["memo"]["mean"] == 50.0 and len(s["memo"]["accuracy_per_run"]) == 2
    assert s["bm25"]["mean"] == 50.0
    assert len(doc["results"]) == 2 * 4 * 2
    bm = next(r for r in doc["results"] if r["method"] == "bm25")
    assert bm["trace"][0]["retrieved"]


async def test_ollama_client_native_api():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.update(body)
        return httpx.Response(
            200,
            json={
                "model": "qwen",
                "message": {"role": "assistant", "content": '{"answer": "ok"}'},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 3,
            },
        )

    cfg = EndpointConfig(provider="ollama", base_url="http://x:11434/v1", model="qwen", num_ctx=8192)
    llm = build_chat_model(cfg, async_client_kwargs={"transport": httpx.MockTransport(handler)})
    m = LangChainChatModel(cfg, llm=llm)
    r = await chat_json(m, [{"role": "user", "content": "hi"}], temperature=0.2)
    assert r == {"answer": "ok"}
    assert seen["format"] == "json" and seen["think"] is False
    assert seen["options"]["num_ctx"] == 8192 and seen["options"]["temperature"] == 0.2
    assert m.usage.calls == 1 and m.usage.completion_tokens == 3


def test_partial_env_override(monkeypatch):
    from memo.config import Settings

    monkeypatch.setenv("MEMO_EXECUTIVE__MODEL", "qwen3:8b")
    monkeypatch.setenv("MEMO_MEMORY__BASE_URL", "http://h:9/v1")
    s = Settings()
    assert s.executive.model == "qwen3:8b" and s.executive.provider == "ollama"
    assert s.memory.base_url == "http://h:9/v1" and s.memory.model == "memory"

# MeMo: Memory as a Model (unofficial local implementation)

> **This is not the official implementation.** It is an independent reimplementation written from the paper
> ([arXiv:2605.15156](https://arxiv.org/abs/2605.15156)) by Quek et al. (2026). The authors' official code is at
> [arunv3rma/MeMo](https://github.com/arunv3rma/MeMo); this repository does not contain or derive from it.

A local, single-GPU implementation of **MeMo**, with a FastAPI backend and a Vite + React frontend for running and
evaluating it on any corpus you load.

MeMo puts new knowledge into a small, dedicated **Memory** model instead of a retrieval index or the main LLM:

1. A **Generator** LLM distils the corpus into *reflection* QA pairs with a five-step pipeline (Alg. 1).
2. The Memory model is fine-tuned on those pairs (answer-only loss), never on raw documents.
3. At inference, a frozen **Executive** LLM queries the Memory model through a structured multi-turn protocol:
   grounding → entity identification → answer seeking → final synthesis.

```
backend/   FastAPI service + the `memo` library (synthesis, training, protocol, baselines, evaluation)
frontend/  Vite + React + TypeScript UI
```

Every model call goes through [LangChain](https://python.langchain.com) chat models (`ChatOllama`, `ChatOpenAI`,
`ChatAnthropic`) in `backend/memo/llm.py`, behind a small `ChatModel` interface that adds a concurrency limit shared
between roles, usage counters and per-provider request settings. Fallback endpoints use `Runnable.with_fallbacks`.
The synthesis pipeline and the protocol are plain async code, not LangGraph: both are fixed by the paper.

## What maps to what in the paper

| Paper | Code |
|---|---|
| Sec. 4.1 / Alg. 1: five-step data synthesis | `backend/memo/synthesis.py`, prompts in `memo/prompts.py` |
| Sec. 4.2 / App. F: SFT, answer-only loss | `backend/memo/train.py` |
| Sec. 4.4 / App. J: structured multi-turn protocol + helpers (Tab. 15) | `backend/memo/protocol.py` |
| App. J.2: single-turn and unstructured protocols (Tab. 16) | `ProtocolConfig.mode` |
| App. E: leave-one-out ablation of steps (Tab. 9) | step toggles in `SynthesisConfig.steps` |
| Sec. 5: BM25 / dense / perfect-retrieval baselines, top-k=9 with backoff | `backend/memo/baselines.py` |
| Sec. 5: binary LLM-judge accuracy, mean ± std over runs | `backend/memo/evaluate.py` |
| App. D: MuSiQue corpus construction (evidence + 1×N negatives, groups per question) | `backend/memo/datasets.py` |

## Hardware plan (RTX 5090, 32 GB)

| Role | Paper | Default here |
|---|---|---|
| Generator, Executive, Judge | Qwen2.5-32B-Instruct / Gemini (judge: Gemini-2.5-Flash-Lite) | your Ollama model (`qwen3.8:27b`) |
| Memory | Qwen2.5-14B-Instruct, full SFT on 8×H100 | Qwen2.5-1.5B-Instruct, full SFT (the paper's own size ablation) |
| Memory serving | n/a | built-in transformers server with micro-batching (`memo.serve_memory`), or vLLM |

The GPU is used in phases:

- **Synthesis:** Ollama only.
- **Training:** Ollama models are unloaded first (`free_gpu`), and synthesis and evaluation are blocked while it runs.
- **Evaluation / playground:** Ollama (about 17–20 GB) plus the Memory server (about 4–6 GB).

## Quickstart (Makefile)

Python dependencies are managed with [uv](https://docs.astral.sh/uv/) (`backend/pyproject.toml` +
`backend/uv.lock`); uv also downloads the pinned Python 3.12 if you don't have it. The Makefile works with GNU make on
Windows (cmd) and on Linux/macOS. On Windows, install both once:

```bash
choco install make uv
```

Then, from the repo root:

```bash
make setup
```

```bash
make dev
```

`make setup` runs `uv sync --extra gpu` (locked deps, CUDA PyTorch, GPU extras) and `npm install`.
`make dev` starts the backend on port 8080 and the UI on http://localhost:5173. Run `make help` to see the other
targets: `test`, `lint`, `check`, `ollama-check`, and `memory-server CKPT=...` to serve a checkpoint by hand.

The manual steps below do the same thing.

## Setup

### 1. Ollama

Check the exact tag with `ollama list` and put it in **Settings** if it isn't `qwen3.8:27b`. Recommended server
environment:

```bash
export OLLAMA_NUM_PARALLEL=4          # match "max concurrency" in Settings
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0      # halves KV-cache VRAM
```

On Windows, set them once with `setx` (for example `setx OLLAMA_NUM_PARALLEL 4`) and restart Ollama from the tray.
Otherwise start it with:

```bash
ollama serve
```

Ollama is reached through `ChatOllama`, which uses Ollama's native `/api/chat`. That lets it set `num_ctx` per
request (Ollama's default 2–4k context would silently truncate the synthesis prompts), switch off thinking mode
(`think: false`) and request `format: json`. Keep `num_ctx` identical for every role that uses the same model, or
Ollama reloads the model between calls.

### 2. Backend

```bash
cd backend
uv sync --extra gpu
```

```bash
uv run uvicorn memo.api.main:app --port 8080
```

`uv sync` without `--extra gpu` skips torch and friends: enough for the UI, synthesis and evaluation against already
running servers, but not for training or serving a Memory model.

**CUDA build.** The RTX 50xx (Blackwell, sm_120) needs CUDA 12.8 or newer wheels. The lock pins torch from PyTorch's
**cu130** index (torch 2.14), which needs an NVIDIA driver that supports CUDA 13 (580+; `nvidia-smi` shows
"CUDA Version: 13.x"). With an older driver, either update it or switch the index in `pyproject.toml` to
`https://download.pytorch.org/whl/cu128` (frozen at torch 2.11) and run `make lock`.

Data (corpora, QA, checkpoints, results) goes to `backend/data/`. Every setting can be changed in the UI or through
env vars, for example `MEMO_EXECUTIVE__MODEL=qwen3:32b` or `MEMO_DATA_DIR=/big/disk/memo`.

### 3. Frontend

```bash
cd frontend
npm install
```

```bash
npm run dev
```

Then open http://localhost:5173. The dev server proxies `/api` to the backend on port 8080.

## Claude API with a local fallback

Generator, Executive and Judge can each run on the Claude API, with a local Ollama model taking over when the API
fails (network or 5xx errors after the SDK's retries, rate limits, exhausted credit, a refusal, or a reply cut off by
`max_tokens`). After 3 failures in a row the API is skipped for 2 minutes, so an outage doesn't add its retry latency to
every call. The Memory role never falls back: it is the trained checkpoint and nothing else can stand in for it.

Set the key in the backend's environment (it is never written to `settings.json`):

```bash
export ANTHROPIC_API_KEY=sk-ant-...      # Windows: setx ANTHROPIC_API_KEY sk-ant-...
```

Then, in **Settings**, pick *Claude API (Anthropic)* for a role and tick *Fall back to another endpoint*, which
defaults to your local Ollama model. The same thing through env vars:

```bash
export MEMO_GENERATOR__PROVIDER=anthropic
export MEMO_GENERATOR__BASE_URL=https://api.anthropic.com
export MEMO_GENERATOR__MODEL=claude-haiku-5-5
export MEMO_GENERATOR__EFFORT=low
export MEMO_GENERATOR__FALLBACK__MODEL=qwen3.8:27b   # other fallback fields default to local Ollama
```

Notes:

- Current Claude models reject `temperature` and assistant prefill, so the client sends neither and asks for JSON in
  the system prompt. Sampling diversity in synthesis therefore comes from the model, not from the temperature.
- Thinking tokens count toward `max_tokens`, so Claude requests use at least 4096. Keep `effort` at `low` unless you
  need more; it is the main cost lever.
- A fallback changes the model mid-run. Synthesis stats report `fallback_calls`, and an evaluation that used a fallback
  stores `fallback_usage` and shows a warning, because its results mix two models.
- While training runs, the GPU is freed by unloading every Ollama model, fallbacks included; Claude API calls don't
  use the GPU.

## Reproducing the MuSiQue experiment

1. **Corpus:** create a project and import MuSiQue (`bdsaglam/musique`, `answerable`, `validation`), or point it at
   the official `musique_ans_v1.0_dev.jsonl`. Start with **100 questions** (the paper uses 1,000). This builds the
   evidence paragraphs plus an equal number of distractors, one group per question, and the eval set.
2. **Synthesis:** run all five steps. Every LLM result is cached on disk, so you can stop and resume.
3. **Memory model:** train Qwen2.5-1.5B-Instruct for 3 epochs. A checkpoint is saved every epoch; the paper
   usually peaks at epoch 2 (App. K). Then click **Serve as memory** on a checkpoint.
4. **Evaluation:** compare `memo`, `no_context`, `bm25`, `dense` and `perfect`, first with a question limit, then
   on everything with 3 runs. The results table shows the paper's MuSiQue numbers for reference.

Rough cost (estimates, not measured): with Ollama at about 4 parallel requests, synthesis for 100 MuSiQue questions
is on the order of 3k Generator calls, so expect hours rather than minutes. One structured-protocol question costs
about 10–20 Executive calls and 20–60 Memory calls.

## Deviations from the paper

- **Prompts are reconstructed.** They follow the method descriptions in Sec. 4.1 / 4.4 and App. J of the paper and
  are not taken from the official repository, whose prompts live in `data_synthesis_pipeline/general_prompt_utils.py`
  and `evaluation_pipeline/general_eval_prompt_utils.py`.
- **Models are smaller,** and the Generator, Executive and Judge are a different model family (Qwen 27B through
  Ollama). The paper's "minimal prior knowledge" check (App. I) is worth re-running with `no_context`, since a newer
  model may know more of MuSiQue's Wikipedia facts.
- **The judge is local by default** (or the Claude API), not Gemini-2.5-Flash-Lite through DeepEval. Exact matches
  skip the judge.
- **The Stage 2 → Stage 3 rule.** The paper says Stage 3 is skipped when no candidates are found, but App. J.2 shows
  answer seeking running on NarrativeQA, where entity identification is rarely used. Here, `no_candidates` skips
  Stage 3 and `not_applicable` (the question doesn't hinge on an entity) goes on to answer seeking without an
  entity.
- **Uncertainty detection** for the streak tracker uses a regex on Memory replies ("I don't know", "not mentioned"…).
- **Not implemented:** HippoRAG2, Cartridges, NarrativeQA / BrowseComp-Plus loaders (upload them as `.jsonl`), and
  model merging (Sec. 4.3).
- **Training defaults:** `max_len` is 1024 instead of 8096 (QA pairs are short), and `sdpa` attention is the default
  because flash-attn support on consumer Blackwell cards varies.

## Tests

```bash
make test
```

The tests run the whole pipeline (synthesis, all three protocols, baselines, evaluation and the API flow) against a
scripted fake LLM, so they need no GPU. `test_e2e_http.py` runs the same flow over real HTTP, through the LangChain
clients, against a local OpenAI-compatible fake server, including a dead Claude endpoint that falls back to it.
`train.py` and `serve_memory.py` need torch and a GPU and are not covered.

## Citation

All credit for the method goes to the paper's authors. If you use MeMo, cite the original paper:

```bibtex
@article{quek2026memo,
  title   = {MeMo: Memory as a Model},
  author  = {Quek, Ryan Wei Heng and Lee, Sanghyuk and
             Leong, Alfred Wei Lun and Verma, Arun and
             Prakash, Alok and Chen, Nancy F. and
             Low, Bryan Kian Hsiang and Rus, Daniela and
             Solar-Lezama, Armando},
  journal = {arXiv preprint arXiv:2605.15156},
  year    = {2026}
}
```

## License

This implementation is released under the [MIT License](LICENSE).

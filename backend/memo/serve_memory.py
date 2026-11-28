"""Minimal OpenAI-compatible server for a trained Memory model (transformers + micro-batching).

    python -m memo.serve_memory --model data/projects/<pid>/models/<run>/checkpoint-123 --port 8001

Exposes GET /v1/models and POST /v1/chat/completions (non-streaming). Requests that arrive
within a few milliseconds of each other are batched into a single ``generate`` call (grouped
by temperature), which matters because the protocol fires many memory sub-queries at once.

LoRA checkpoints (a directory containing adapter_config.json) are merged onto their base model.
If you have vLLM, ``vllm serve <checkpoint> --served-model-name memory`` works as well.
"""

from __future__ import annotations

import argparse
import asyncio
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class _Req:
    messages: list[dict]
    temperature: float
    max_tokens: int
    future: asyncio.Future = field(default_factory=lambda: asyncio.get_running_loop().create_future())


def build_app(model_path: str, served_name: str, max_batch: int, batch_wait_ms: float, device: str):
    import torch
    from fastapi import FastAPI, HTTPException
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(model_path)
    if (path / "adapter_config.json").exists():
        from peft import AutoPeftModelForCausalLM

        model = AutoPeftModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.to(device).eval()

    app = FastAPI(title="MeMo memory server")
    queue: asyncio.Queue[_Req] = asyncio.Queue()

    def _generate(batch: list[_Req]) -> list[str]:
        prompts = [tok.apply_chat_template(r.messages, tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        temp = batch[0].temperature
        kwargs = dict(max_new_tokens=max(r.max_tokens for r in batch), pad_token_id=tok.pad_token_id)
        if temp > 0:
            kwargs.update(do_sample=True, temperature=temp, top_p=0.95)
        else:
            kwargs.update(do_sample=False)
        with torch.inference_mode():
            out = model.generate(**enc, **kwargs)
        gen = out[:, enc["input_ids"].shape[1] :]
        texts = []
        for r, g in zip(batch, gen, strict=True):
            texts.append(tok.decode(g[: r.max_tokens], skip_special_tokens=True).strip())
        return texts

    async def worker() -> None:
        while True:
            first = await queue.get()
            batch = [first]
            deadline = time.monotonic() + batch_wait_ms / 1000
            while len(batch) < max_batch:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            # one generate call per temperature value
            by_temp: dict[float, list[_Req]] = {}
            for r in batch:
                by_temp.setdefault(round(r.temperature, 3), []).append(r)
            for group in by_temp.values():
                try:
                    texts = await asyncio.to_thread(_generate, group)
                    for r, t in zip(group, texts, strict=True):
                        if not r.future.done():
                            r.future.set_result(t)
                except Exception as exc:  # surface errors to the callers
                    for r in group:
                        if not r.future.done():
                            r.future.set_exception(exc)

    @app.on_event("startup")
    async def _start() -> None:
        asyncio.create_task(worker())

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": served_name, "object": "model", "owned_by": "memo"}]}

    @app.get("/health")
    async def health():
        return {"ok": True, "model": served_name, "path": str(path)}

    @app.post("/v1/chat/completions")
    async def chat(body: dict):
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise HTTPException(400, "messages required")
        req = _Req(
            messages=msgs,
            temperature=float(body.get("temperature", 0.0) or 0.0),
            # ChatOpenAI sends max_completion_tokens (OpenAI's newer name); older clients send max_tokens.
            max_tokens=min(int(body.get("max_completion_tokens") or body.get("max_tokens") or 256), 1024),
        )
        await queue.put(req)
        text = await req.future
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": served_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint dir (HF format)")
    ap.add_argument("--served-name", default="memory")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--batch-wait-ms", type=float, default=15)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import uvicorn

    app = build_app(args.model, args.served_name, args.max_batch, args.batch_wait_ms, args.device)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

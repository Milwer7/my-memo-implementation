"""Supervised fine-tuning of the Memory model on Q_final (paper Sec. 4.2, App. F/O).

Loss = next-token NLL over ANSWER tokens only, conditioned on the question (never on documents):
    L(φ) = - Σ_{(q,a)∈Q_final} Σ_t log M_φ(a_t | q, a_<t)

Run as a subprocess (so its GPU memory is released when it exits):

    python -m memo.train --data qa_final.jsonl --out runs/r1 \
        --base Qwen/Qwen2.5-1.5B-Instruct --epochs 3

Writes ``metrics.jsonl`` (one JSON per log step) and ``status.json`` into --out, and saves an
inference-ready checkpoint (model + tokenizer, no optimizer state) at the end of every epoch,
because the paper reports results at the best epoch (App. K: usually epoch 2).

Requires: torch, transformers (+ peft for --lora). See requirements-gpu.txt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from .prompts import memory_messages


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train a MeMo Memory model")
    ap.add_argument("--data", required=True, help="qa_final.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-5 (full) / 2e-4 (LoRA)")
    ap.add_argument("--effective-batch", type=int, default=256)
    ap.add_argument("--micro-batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=1024, help="paper: 8096; QA pairs are short")
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--attn", default="sdpa", help="sdpa | flash_attention_2 | eager")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args(argv)


def _status(out: Path, **kw) -> None:
    (out / "status.json").write_text(json.dumps({"updated_at": time.time(), **kw}), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _status(out, state="loading")

    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    random.Random(args.seed).shuffle(rows)
    if args.max_samples:
        rows = rows[: args.max_samples]

    # The chat template must match inference exactly (same system prompt, see prompts.py).
    # Work out what the template puts around an assistant answer (e.g. "<|im_end|>\n", or an
    # empty think block for hybrid-reasoning templates) by rendering a marker answer.
    marker = "☃ANSWER☃"
    full = tok.apply_chat_template(memory_messages("x") + [{"role": "assistant", "content": marker}], tokenize=False)
    prompt_only = tok.apply_chat_template(memory_messages("x"), tokenize=False, add_generation_prompt=True)
    if not full.startswith(prompt_only):
        raise SystemExit("Chat template renders prompts inconsistently; pick another base model.")
    rest = full[len(prompt_only) :]
    prefix, suffix = rest.split(marker, 1)

    class QADataset(Dataset):
        def __init__(self, rows):
            self.items = []
            skipped = 0
            for r in rows:
                p_ids = tok(
                    tok.apply_chat_template(memory_messages(r["question"]), tokenize=False, add_generation_prompt=True),
                    add_special_tokens=False,
                )["input_ids"]
                a_ids = tok(prefix + r["answer"] + suffix, add_special_tokens=False)["input_ids"]
                ids = p_ids + a_ids
                if len(ids) > args.max_len:
                    skipped += 1
                    continue
                # answer-only loss: mask the prompt
                self.items.append((ids, [-100] * len(p_ids) + a_ids))
            print(json.dumps({"dataset_size": len(self.items), "skipped_too_long": skipped}), flush=True)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            ids, labels = self.items[i]
            return {"input_ids": ids, "labels": labels}

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), m), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), m), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), m), dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["input_ids"])
            ids[i, :n] = torch.tensor(b["input_ids"])
            labels[i, :n] = torch.tensor(b["labels"])
            attn[i, :n] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}

    ds = QADataset(rows)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, attn_implementation=args.attn)
    model.config.use_cache = False
    if args.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )
        model.print_trainable_parameters()
    lr = args.lr if args.lr is not None else (2e-4 if args.lora else 2e-5)
    grad_accum = max(1, args.effective_batch // args.micro_batch)
    steps_per_epoch = math.ceil(len(ds) / (args.micro_batch * grad_accum))

    targs = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        optim="adamw_torch_fused",
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=max(1, min(10, steps_per_epoch // 20 or 1)),
        save_strategy="epoch",
        save_only_model=True,
        report_to=[],
        group_by_length=True,
        # Windows spawns workers and cannot pickle the dataset class defined in main()
        dataloader_num_workers=0 if os.name == "nt" else 2,
        remove_unused_columns=False,
        seed=args.seed,
    )

    class JsonLogger(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):
            if not logs:
                return
            rec = {"step": state.global_step, "max_steps": state.max_steps, "epoch": state.epoch, **logs}
            with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            _status(out, state="training", step=state.global_step, max_steps=state.max_steps, epoch=state.epoch)

        def on_save(self, a, state, control, **kw):
            ckpt = out / f"checkpoint-{state.global_step}"
            if ckpt.exists():
                tok.save_pretrained(ckpt)  # make every checkpoint servable on its own
                (ckpt / "memo_epoch.json").write_text(json.dumps({"epoch": state.epoch}), encoding="utf-8")

    trainer_kwargs = dict(model=model, args=targs, train_dataset=ds, data_collator=collate, callbacks=[JsonLogger()])
    try:
        trainer = Trainer(processing_class=tok, **trainer_kwargs)
    except TypeError:  # older transformers
        trainer = Trainer(tokenizer=tok, **trainer_kwargs)

    _status(out, state="training", step=0, max_steps=steps_per_epoch * math.ceil(args.epochs))
    trainer.train()

    final = out / "final"
    if args.lora:
        model = model.merge_and_unload()
    model.save_pretrained(final)
    tok.save_pretrained(final)
    _status(out, state="completed", final=str(final))


if __name__ == "__main__":
    main()

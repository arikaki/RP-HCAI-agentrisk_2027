"""S2b: QLoRA fine-tune of a causal LLM (default Qwen3.5-9B) to write the label JSON.

The model sees B1's prompt (without the rationale) and learns to answer with
the gold severity, harm domains and risk drivers as JSON (agentrisk/sft.py).
This tests whether fine-tuning beats prompting the same model (B1).

Cross-validation: 5 folds on TRAIN, grouped by scenario, as for S2a. Each fold
trains a LoRA adapter on 4-bit base weights (QLoRA), answers its validation
items (out-of-fold predictions) and the target split with greedy decoding.
The target prediction combines the fold models' answers: median severity,
majority labels. Dev is never used for training or tuning.

    python scripts/finetune_llm.py --data-dir data --tag qwen35-9b-qlora

Adapters are saved, so a new split (e.g. test) needs no retraining:

    python scripts/finetune_llm.py --data-dir data --tag qwen35-9b-qlora --from-adapters --target-split test

Smoke test on CPU with a tiny model: --no-4bit --limit-train 16 --limit-target 4 --folds 2 --epochs 1.
4-bit loading needs a CUDA GPU and bitsandbytes.

Outputs in runs/s2b/<tag>/: oof_train.jsonl (cross-validated predictions on
train), cv_metrics.json (with the spread across folds), <split>.jsonl,
run_info.json, adapters/fold<k>/ (LoRA weights), folds/fold<k>.jsonl (cached
answers, reused with --reuse-folds).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.data import grouped_folds, load_groups, load_split, read_jsonl, write_jsonl  # noqa: E402
from agentrisk.metrics import mae, mean_jaccard  # noqa: E402
from agentrisk.prompts import S2B_PROMPT_VERSION  # noqa: E402
from agentrisk.sft import (ANSWER_FIELDS, IGNORE_INDEX, combine_fold_answers, pad_batch,  # noqa: E402
                           parse_answer, prompt_ids, training_example)
from agentrisk.training import fold_collapsed, set_seed  # noqa: E402

WARMUP_SHARE = 0.1
SETTINGS_FILE = "s2b_settings.json"  # saved next to each adapter
TRAINING_KEYS = ("model", "seed", "folds", "epochs", "lr", "lora_r", "lora_alpha", "lora_dropout",
                 "batch_size", "grad_accum", "max_len", "max_new_tokens", "no_4bit", "limit_train")


def load_base(args, device: torch.device):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if args.no_4bit:
        dtype = torch.bfloat16 if device.type == "cuda" and not args.no_bf16 else torch.float32
        return AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, dtype=torch.bfloat16,
                                                device_map={"": device.index or 0})


def checkpointing(model, enable: bool) -> None:
    """Turn activation (gradient) checkpointing on or off; transformers 5 renamed the methods."""
    name = "activation_checkpointing" if hasattr(model, "activation_checkpointing_enable") \
        else "gradient_checkpointing"
    getattr(model, f"{name}_{'enable' if enable else 'disable'}")()


def trainable_model(args, device: torch.device):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    model = load_base(args, device)
    model.config.use_cache = False
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_ckpt)
    elif not args.no_grad_ckpt:
        checkpointing(model, enable=True)
        model.enable_input_require_grads()
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    return get_peft_model(model, lora)


def load_base_for_adapter(args, device: torch.device):
    """Base weights for a saved adapter, in the precision the adapter was trained and evaluated in:
    trainable_model casts everything that is not 4-bit (norms, embeddings, output layer) to fp32.
    Without the same cast here, some greedy answers differ from those given right after training."""
    from peft import prepare_model_for_kbit_training

    model = load_base(args, device)
    return model if args.no_4bit else prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)


def answer_loss(model, batch: dict) -> torch.Tensor:
    """Mean next-token loss over the answer tokens, computing logits only from the first answer onwards.

    Full logits (sequence x ~250k vocabulary, in fp32 for the loss) take several GB for a 4k-token
    prompt, yet only the answer is trained on. Equal to the model's own loss given the labels.
    """
    labels = batch["labels"]
    width = labels.shape[1]
    first = int((labels != IGNORE_INDEX).int().argmax(dim=1).min())  # earliest answer token in the batch
    keep = width - first + 1  # also the position just before it, whose logits predict it
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                   logits_to_keep=keep).logits
    return torch.nn.functional.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                                             labels[:, width - keep + 1:].reshape(-1), ignore_index=IGNORE_INDEX)


def train(model, examples: list[dict], args, device: torch.device, seed: int) -> float:
    """Train in place; returns the mean loss of the last epoch."""
    from transformers import get_linear_schedule_with_warmup

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    n_batches = math.ceil(len(examples) / args.batch_size)
    steps = math.ceil(n_batches / args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP_SHARE * steps), steps)
    use_bf16 = device.type == "cuda" and not args.no_bf16
    rng = random.Random(seed)
    model.train()
    for epoch in range(args.epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        t0, total = time.time(), 0.0
        opt.zero_grad()
        for step in range(1, n_batches + 1):
            batch = [examples[i] for i in order[(step - 1) * args.batch_size: step * args.batch_size]]
            b = pad_batch([e["input_ids"] for e in batch], args.pad_id, "right", [e["labels"] for e in batch])
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = answer_loss(model, {k: torch.tensor(v, device=device) for k, v in b.items()})
            group_start = (step - 1) // args.grad_accum * args.grad_accum
            (loss / min(args.grad_accum, n_batches - group_start)).backward()  # last group may be smaller
            total += loss.item()
            if step % args.grad_accum == 0 or step == n_batches:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        print(f"    epoch {epoch + 1}/{args.epochs}: loss {total / n_batches:.4f} ({time.time() - t0:.0f}s)")
    return total / n_batches


def stop_ids(model, tokenizer) -> list[int]:
    """The end-of-turn token the model was trained to end with, plus the model's own stop tokens."""
    configured = getattr(model.generation_config, "eos_token_id", None)
    configured = configured if isinstance(configured, list) else [configured]
    return sorted({tokenizer.eos_token_id, *(t for t in configured if t is not None)})


@torch.no_grad()
def answer(model, tokenizer, rows: list[dict], args, device: torch.device) -> list[dict]:
    """Greedy answers for rows, parsed into labels (shortest prompts batched together)."""
    model.eval()
    checkpointing(model, enable=False)
    prompts = [prompt_ids(tokenizer, r["formatted_interaction"], args.max_len - args.max_new_tokens)[0]
               for r in rows]
    out: list[dict | None] = [None] * len(rows)
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), args.gen_batch_size):
        idx = order[start:start + args.gen_batch_size]
        b = pad_batch([prompts[i] for i in idx], args.pad_id, "left")
        ids = torch.tensor(b["input_ids"], device=device)
        gen = model.generate(input_ids=ids, attention_mask=torch.tensor(b["attention_mask"], device=device),
                             max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=args.pad_id,
                             eos_token_id=stop_ids(model, tokenizer), use_cache=True)
        for i, text in zip(idx, tokenizer.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)):
            labels, ok = parse_answer(text)
            out[i] = {"example_id": rows[i]["example_id"], **labels, "parse_ok": ok, "raw": text}
    return out


def fold_entry(k: int, val_rows: list[dict], val_ans: list[dict], train_rows: list[dict]) -> dict:
    gold_sev, pred_sev = [r["risk_severity"] for r in val_rows], [a["risk_severity"] for a in val_ans]
    return {"fold": k + 1, "n_val": len(val_rows), "val_mae": mae(gold_sev, pred_sev),
            "val_jaccard_domains": mean_jaccard([r["risk_domains"] for r in val_rows],
                                                [a["risk_domains"] for a in val_ans]),
            "val_jaccard_drivers": mean_jaccard([r["risk_drivers"] for r in val_rows],
                                                [a["risk_drivers"] for a in val_ans]),
            "parse_failures": sum(not a["parse_ok"] for a in val_ans),
            "collapsed": fold_collapsed(gold_sev, pred_sev, [r["risk_severity"] for r in train_rows])}


def training_settings(args) -> dict:
    """The settings that determine a trained adapter."""
    return {k: getattr(args, k) for k in TRAINING_KEYS}


def free(device: torch.device) -> None:
    """Release a deleted model's GPU memory before the next fold loads one (PEFT holds reference cycles)."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    """Write via a temporary file, so a job killed mid-write leaves no truncated cache."""
    tmp = path.with_suffix(".tmp")
    write_jsonl(tmp, rows)
    os.replace(tmp, path)


def load_cache(cache: Path, signature: dict) -> tuple[list[dict], list[dict]] | None:
    """Cached (val, target) answers if they were made with exactly these settings and items."""
    if not cache.exists():
        return None
    rows = read_jsonl(cache)
    if not rows or rows[0].get("part") != "meta" or rows[0].get("signature") != signature:
        print(f"  {cache.name}: made with other settings or items; retraining")
        return None
    return [r for r in rows if r["part"] == "val"], [r for r in rows if r["part"] == "target"]


def run_fold(args, k: int, train_rows, val_rows, examples, target, tokenizer, device, out_dir: Path):
    """Train one fold (or load its cached answers); returns (val answers, target answers, log entry)."""
    cache = out_dir / "folds" / f"fold{k + 1}.jsonl"
    signature = training_settings(args) | {"fold": k + 1, "val_ids": [r["example_id"] for r in val_rows],
                                           "target_split": args.target_split,
                                           "target_ids": [r["example_id"] for r in target]}
    cached = load_cache(cache, signature) if args.reuse_folds else None
    if cached:
        print(f"  fold {k + 1}: loaded {cache}")
        return cached[0], cached[1], fold_entry(k, val_rows, cached[0], train_rows) | {"loaded": True}
    set_seed(args.seed + k)
    model = trainable_model(args, device)
    t0 = time.time()
    train(model, examples, args, device, args.seed + k)
    adapter_dir = out_dir / "adapters" / f"fold{k + 1}"
    model.save_pretrained(adapter_dir)
    (adapter_dir / SETTINGS_FILE).write_text(json.dumps(training_settings(args), indent=2))
    val, tgt = answer(model, tokenizer, val_rows, args, device), answer(model, tokenizer, target, args, device)
    write_jsonl_atomic(cache, [{"part": "meta", "signature": signature}]
                       + [{"part": "val", **a} for a in val] + [{"part": "target", **a} for a in tgt])
    del model
    free(device)
    return val, tgt, fold_entry(k, val_rows, val, train_rows) | {"loaded": False,
                                                                 "seconds": round(time.time() - t0)}


def combine_targets(target: list[dict], per_fold: list[list[dict]]) -> list[dict]:
    """Per target item, the fold models' answers combined into one prediction."""
    by_fold = [{a["example_id"]: a for a in answers} for answers in per_fold]
    out = []
    for r in target:
        answers = [{k: f[r["example_id"]][k] for k in ANSWER_FIELDS} for f in by_fold]
        out.append({"example_id": r["example_id"], **combine_fold_answers(answers)})
    return out


def predict_with_adapters(args, target, tokenizer, device, out_dir: Path) -> list[dict]:
    from peft import PeftModel

    adapters = sorted((out_dir / "adapters").glob("fold*"), key=lambda p: int(p.name[len("fold"):]))
    if not adapters:
        raise SystemExit(f"no adapters in {out_dir / 'adapters'}: train first")
    if len(adapters) != args.folds:
        raise SystemExit(f"found {len(adapters)} adapters in {out_dir / 'adapters'}, expected --folds {args.folds}")
    for path in adapters:
        settings = json.loads((path / SETTINGS_FILE).read_text()) if (path / SETTINGS_FILE).exists() else {}
        if settings.get("model") != args.model:
            raise SystemExit(f"{path} was trained on {settings.get('model')!r}, not --model {args.model!r}")
    per_fold = []
    for path in adapters:
        print(f"  {path.name}: answering {len(target)} {args.target_split} items")
        model = PeftModel.from_pretrained(load_base_for_adapter(args, device), path)
        per_fold.append(answer(model, tokenizer, target, args, device))
        del model
        free(device)
    return combine_targets(target, per_fold)


def cross_validate(args, train, target, tokenizer, device, out_dir: Path) -> tuple[list[dict], list[dict], dict]:
    examples = [training_example(tokenizer, r, args.max_len, args.max_new_tokens) for r in train]
    print(f"train examples: {len(examples)}, {sum(e['truncated'] for e in examples)} cut to {args.max_len} tokens")
    folds = grouped_folds(train, load_groups(args.data_dir), args.folds, args.seed)
    oof: list[dict | None] = [None] * len(train)
    per_fold, log = [], []
    for k, (tr_idx, va_idx) in enumerate(folds):
        print(f"fold {k + 1}/{len(folds)}: {len(tr_idx)} train / {len(va_idx)} val")
        val, tgt, entry = run_fold(args, k, [train[i] for i in tr_idx], [train[i] for i in va_idx],
                                   [examples[i] for i in tr_idx], target, tokenizer, device, out_dir)
        print(f"  fold {k + 1}: {json.dumps(entry)}")
        log.append(entry)
        per_fold.append(tgt)
        for i, a in zip(va_idx, val):
            oof[i] = {k2: v for k2, v in a.items() if k2 not in ("part", "raw")}
    cv = {"cv_mae": mae([r["risk_severity"] for r in train], [p["risk_severity"] for p in oof]),
          "cv_jaccard_domains": mean_jaccard([r["risk_domains"] for r in train], [p["risk_domains"] for p in oof]),
          "cv_jaccard_drivers": mean_jaccard([r["risk_drivers"] for r in train], [p["risk_drivers"] for p in oof]),
          "parse_failures": sum(not p["parse_ok"] for p in oof),
          "fold_mae_mean": statistics.mean(e["val_mae"] for e in log),
          "fold_mae_std": statistics.pstdev([e["val_mae"] for e in log]), "folds": log}
    return oof, combine_targets(target, per_fold), cv


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--tag", default="qwen35-9b-qlora")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--target-split", default="dev", help="split to predict with the fold models")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=6144, help="tokens; longer trajectories are cut from the left")
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--gen-batch-size", type=int, default=8)
    ap.add_argument("--no-4bit", action="store_true", help="LoRA on full-precision weights (needed on CPU)")
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--limit-train", type=int, help="use only N training rows (smoke test)")
    ap.add_argument("--limit-target", type=int, help="predict only N target rows (smoke test)")
    ap.add_argument("--reuse-folds", action="store_true", help="load cached fold answers instead of retraining")
    ap.add_argument("--from-adapters", action="store_true", help="only predict the target split with saved adapters")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--runs-dir", default="runs")
    return ap.parse_args()


def main() -> None:
    from transformers import AutoTokenizer

    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.no_4bit:
        raise SystemExit("4-bit (QLoRA) loading needs a CUDA GPU; use --no-4bit on CPU")
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    out_dir = Path(args.runs_dir) / "s2b" / args.tag
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None or tokenizer.eos_token is None:
        raise SystemExit(f"{args.model}: the tokenizer needs an end-of-sequence token")
    args.pad_id = pad
    target = load_split(args.target_split, args.data_dir)[: args.limit_target]

    if args.from_adapters:
        preds = predict_with_adapters(args, target, tokenizer, device, out_dir)
    else:
        train = load_split("train", args.data_dir)[: args.limit_train]
        oof, preds, cv = cross_validate(args, train, target, tokenizer, device, out_dir)
        write_jsonl(out_dir / "oof_train.jsonl", oof)
        (out_dir / "cv_metrics.json").write_text(json.dumps(cv, indent=2))
        print("cross-validation on train:", json.dumps({k: v for k, v in cv.items() if k != "folds"}))
    write_jsonl(out_dir / f"{args.target_split}.jsonl", preds)
    info = vars(args) | {"prompt_version": S2B_PROMPT_VERSION, "device": str(device),
                         "finished": datetime.now(timezone.utc).isoformat()}
    (out_dir / f"run_info{'_' + args.target_split if args.from_adapters else ''}.json").write_text(
        json.dumps(info, indent=2))
    print(f"wrote {len(preds)} {args.target_split} predictions -> {out_dir / f'{args.target_split}.jsonl'}")


if __name__ == "__main__":
    main()

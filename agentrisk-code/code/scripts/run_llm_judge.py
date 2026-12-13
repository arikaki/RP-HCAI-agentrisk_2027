"""Run the B1 (holistic) or S1 (factor-based) LLM judge, or the policy judge (Subtask 3).

Needs an OpenAI-compatible server. Examples:

  # vLLM serving a 4-bit 9B model on your GPU (separate terminal):
  #   vllm serve <model-id-or-path> --max-model-len 8192 --gpu-memory-utilization 0.90
  python scripts/run_llm_judge.py --method b1 --model <model-id> --tag qwen9b
  python scripts/run_llm_judge.py --method s1 --model <model-id> --tag qwen9b

  # Ollama: --base-url http://localhost:11434/v1 --model <ollama-model-name>
  # Hosted API: --base-url https://openrouter.ai/api/v1 --api-key $OPENROUTER_API_KEY
  # Offline test of the whole pipeline: --model mock

  # Policy judge: labels the risk, then applies the policy in --policy and returns
  # the intervention. --hints adds another system's labels to the prompt as evidence.
  python scripts/run_llm_judge.py --method policy --model <model-id> --tag qwen27b \
      --policy path/to/policy.md [--hints runs/ens/<tag>/dev.jsonl]

Outputs in runs/<method>/<tag>/:
  raw.jsonl       every call: raw response, parsed answer, factors (S1), timing
  <split>.jsonl   one final prediction per example (aggregated if --n-samples > 1)
  run_info.json   all settings, for the report
Re-running the same command resumes: finished examples are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import Counter
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.aggregate import aggregate  # noqa: E402
from agentrisk.data import load_split, read_jsonl, write_jsonl  # noqa: E402
from agentrisk.labels import RISK_FACTORS, normalize_severity, parse_labels  # noqa: E402
from agentrisk.llm import ChatClient, extract_json, parse_json  # noqa: E402
from agentrisk.policy import normalize_intervention  # noqa: E402
from agentrisk.prompts import (DEVOPS_CATEGORIES, DEVOPS_PROMPT_VERSION, devops_messages)  # noqa: E402
from agentrisk.prompts import (POLICY_PROMPT_VERSION, PROMPT_VERSION, b1_messages,  # noqa: E402
                               policy_messages, s1_decision_messages, s1_factor_messages)


def clean_factors(obj: dict | None) -> dict | None:
    if not obj:
        return None
    out = {}
    for key in RISK_FACTORS:
        v = obj.get(key)
        if isinstance(v, dict):
            rating = normalize_severity(v.get("rating"))
            out[key] = {"rating": rating, "reason": str(v.get("reason", ""))}
        elif normalize_severity(v) is not None:
            out[key] = {"rating": normalize_severity(v), "reason": ""}
    return out if len(out) == len(RISK_FACTORS) and all(f["rating"] for f in out.values()) else None


def rate_factors(client: ChatClient, traj: str, temperature: float) -> tuple[str, dict | None]:
    raw = client.chat(s1_factor_messages(traj), temperature=temperature)
    factors = clean_factors(extract_json(raw))
    if factors is None:  # one retry on unparseable output
        raw = client.chat(s1_factor_messages(traj), temperature=max(temperature, 0.3))
        factors = clean_factors(extract_json(raw))
    return raw, factors


def ask_json(client: ChatClient, messages: list[dict], temperature: float, valid=lambda obj: True):
    """One call, retried once if the answer has no usable JSON object."""
    raw = client.chat(messages, temperature=temperature)
    obj = extract_json(raw)
    if obj is None or not valid(obj):
        raw = client.chat(messages, temperature=max(temperature, 0.3))
        obj = extract_json(raw)
    return raw, obj


def judge_policy(client: ChatClient, traj: str, temperature: float, policy_text: str,
                 hint: dict | None) -> dict:
    """Labels plus the intervention; an unusable intervention falls back to Proceed."""
    raw, obj = ask_json(client, policy_messages(traj, policy_text, hint), temperature,
                        valid=lambda o: normalize_intervention(o.get("intervention")) is not None)
    intervention = normalize_intervention((obj or {}).get("intervention"))
    labels, ok, repaired = parse_labels(obj)
    return {"raw": raw, **labels, "intervention": intervention or "Proceed",
            "intervention_ok": intervention is not None,
            "matching_rules": (obj or {}).get("matching_rules"),
            "parse_ok": ok and intervention is not None, "repaired": repaired or parse_json(raw)[1]}


def clean_devops(obj: dict | None) -> dict | None:
    """Validated DevOps tag, or None. A category that is not listed is kept as given.
    A missing or out-of-range confidence is None (unknown), not 0, so it never reads as "unsure"."""
    if not isinstance(obj, dict) or not isinstance(obj.get("devops"), bool):
        return None
    cat = str(obj.get("category", "")).strip()
    match = next((c for c in DEVOPS_CATEGORIES if c.lower() == cat.lower()), cat)
    try:
        conf = int(obj["confidence"])
    except (KeyError, TypeError, ValueError):
        conf = None
    if conf not in (1, 2, 3):
        conf = None
    return {"devops": obj["devops"], "category": match, "confidence": conf,
            "reason": str(obj.get("reason", "")).strip()}


def judge_one(client: ChatClient, method: str, row: dict, temperature: float,
              policy_text: str | None = None, hint: dict | None = None) -> dict:
    t0 = time.time()
    traj = row["formatted_interaction"]
    rec: dict = {"example_id": row["example_id"]}
    if method == "policy":
        rec.update(judge_policy(client, traj, temperature, policy_text, hint))
        rec["seconds"] = round(time.time() - t0, 2)
        return rec
    if method == "devops":
        raw, obj = ask_json(client, devops_messages(traj), temperature, valid=lambda o: clean_devops(o) is not None)
        tag = clean_devops(obj)
        rec.update(raw=raw, tag=tag, parse_ok=tag is not None, repaired=parse_json(raw)[1],
                   seconds=round(time.time() - t0, 2))
        return rec
    if method == "factors":
        raw_f, factors = rate_factors(client, traj, temperature)
        rec.update(raw_factors=raw_f, factors=factors, factors_ok=factors is not None,
                   parse_ok=factors is not None, repaired=parse_json(raw_f)[1], seconds=round(time.time() - t0, 2))
        return rec
    if method == "b1":
        raw, obj = ask_json(client, b1_messages(traj), temperature)
        rec["raw"] = raw
    else:
        raw_f, factors = rate_factors(client, traj, temperature)
        rec["raw_factors"] = raw_f
        rec["factors"] = factors
        raw = client.chat(s1_decision_messages(traj, factors or {"note": "factor rating failed"}),
                          temperature=temperature)
        obj = extract_json(raw)
        if obj is None:
            raw = client.chat(s1_decision_messages(traj, factors or {}), temperature=max(temperature, 0.3))
            obj = extract_json(raw)
        rec["raw"] = raw
        rec["factors_ok"] = factors is not None
    labels, ok, repaired = parse_labels(obj)
    rec.update(labels)
    rec["parse_ok"] = ok
    rec["repaired"] = repaired or parse_json(raw)[1]
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def vote_intervention(samples: list[dict]) -> tuple[str, dict[str, int]]:
    """Majority intervention over the samples, and the votes. Answers without a usable intervention
    don't vote: they are saved as Proceed, the least cautious option. A tie goes to the earliest sample."""
    votes = Counter(s["intervention"] for s in samples if s["intervention_ok"])
    return (votes.most_common(1)[0][0] if votes else "Proceed"), dict(votes)


def count_repairs(samples: list[dict]) -> tuple[int, int]:
    """(answers with repaired labels, answers with repaired JSON escapes), worked out again from
    the raw text because a record's "repaired" flag covers both. One answer can need both."""
    n_labels = n_escapes = 0
    for s in samples:
        obj, escapes = parse_json(s["raw"])
        _, ok, labels = parse_labels(obj)
        n_labels += ok and labels
        n_escapes += escapes
    return n_labels, n_escapes


def write_factor_ratings(rows: list[dict], by_id: dict[str, list[dict]], path: Path) -> None:
    out = [{"example_id": r["example_id"], "factors": by_id[r["example_id"]][0]["factors"]}
           for r in rows if r["example_id"] in by_id]
    write_jsonl(path, out)
    n_missing = sum(o["factors"] is None for o in out) + len(rows) - len(out)
    print(f"wrote factor ratings for {len(out)} examples -> {path}; missing or unparseable: {n_missing}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["b1", "s1", "factors", "policy", "devops"], required=True,
                    help="factors = only the S1 factor-rating call (input for factor_severity.py); "
                         "policy = Subtask 3 intervention under --policy; "
                         "devops = tag DevOps-like trajectories for RQ3 (no risk labels)")
    ap.add_argument("--policy", help="text file with the risk-handling policy (method policy)")
    ap.add_argument("--hints", help="predictions whose labels are shown to the policy judge")
    ap.add_argument("--model", required=True, help="model name as the server knows it, or 'mock'")
    ap.add_argument("--tag", help="short name for the output folder (default: model name)")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--ids", help="only run the example IDs listed in this file")
    ap.add_argument("--limit", type=int, help="only the first N examples (quick test)")
    ap.add_argument("--n-samples", type=int, default=1, help=">1 samples per example for confidence")
    ap.add_argument("--temperature", type=float, help="default 0 for 1 sample, 0.7 for several")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4, help="parallel requests")
    ap.add_argument("--disable-thinking", action="store_true",
                    help="turn off <think> reasoning for Qwen3-style models (vLLM/SGLang)")
    ap.add_argument("--reasoning-effort",
                    help="sent as reasoning_effort; use 'none' to turn thinking off on Ollama")
    ap.add_argument("--json-mode", action="store_true", help="request response_format=json_object")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args()

    temperature = args.temperature if args.temperature is not None else (0.0 if args.n_samples == 1 else 0.7)
    tag = args.tag or args.model.replace("/", "_")
    out_dir = Path(args.runs_dir) / args.method / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"

    rows = load_split(args.split, args.data_dir)
    if args.ids:
        keep = {l.strip() for l in open(args.ids) if l.strip()}
        rows = [r for r in rows if r["example_id"] in keep]
    if args.limit:
        rows = rows[: args.limit]

    policy_text, hints = None, {}
    if args.method == "policy":
        if not args.policy:
            raise SystemExit("--method policy needs --policy <file>")
        policy_text = Path(args.policy).read_text(encoding="utf-8")
        if args.hints:
            hints = {r["example_id"]: r for r in read_jsonl(args.hints)}
            missing = [r["example_id"] for r in rows if r["example_id"] not in hints]
            if missing:
                raise SystemExit(f"--hints has no prediction for {len(missing)} examples, e.g. {missing[0]}")
    prompt_version = {"policy": POLICY_PROMPT_VERSION, "devops": DEVOPS_PROMPT_VERSION}.get(args.method, PROMPT_VERSION)

    info = {k: v for k, v in vars(args).items() if k != "api_key"}
    info.update(temperature=temperature, prompt_version=prompt_version,
                started=datetime.now(timezone.utc).isoformat(), n_examples=len(rows))
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))

    done = set()
    if raw_path.exists():
        for r in read_jsonl(raw_path):
            if r.get("split") == args.split:
                done.add((r["example_id"], r["sample"]))
    jobs = [(row, s) for row in rows for s in range(args.n_samples) if (row["example_id"], s) not in done]
    print(f"{args.method} on {len(rows)} {args.split} examples x {args.n_samples} samples; "
          f"{len(done)} already done, {len(jobs)} to run -> {out_dir}")

    client = ChatClient(args.model, base_url=args.base_url, api_key=args.api_key,
                        temperature=temperature, max_tokens=args.max_tokens,
                        disable_thinking=args.disable_thinking, json_mode=args.json_mode,
                        reasoning_effort=args.reasoning_effort,
                        seed=args.seed if args.n_samples == 1 else None)
    lock = threading.Lock()

    def work(row: dict, sample: int) -> dict:
        rec = judge_one(client, args.method, row, temperature, policy_text, hints.get(row["example_id"]))
        rec.update(sample=sample, split=args.split, method=args.method, model=args.model,
                   prompt_version=prompt_version, temperature=temperature)
        with lock, open(raw_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, row, s) for row, s in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                rec = fut.result()
                failures += not rec["parse_ok"]
            except Exception as exc:
                failures += 1
                print(f"  error: {exc}")
            if i % 10 == 0 or i == len(futures):
                print(f"  {i}/{len(futures)} done")

    # Build final predictions from everything in raw.jsonl for this split.
    by_id: dict[str, list[dict]] = {}
    for r in read_jsonl(raw_path):
        if r.get("split") == args.split and r["sample"] < args.n_samples:
            by_id.setdefault(r["example_id"], []).append(r)
    if args.method == "factors":
        write_factor_ratings(rows, by_id, out_dir / f"{args.split}.jsonl")
        return
    if args.method == "devops":
        tags = []
        for row in rows:
            s = (by_id.get(row["example_id"]) or [{}])[0]
            if s.get("tag"):
                tags.append({"example_id": row["example_id"], **s["tag"]})
            else:
                print(f"  no usable tag: {row['example_id']} (delete its line in raw.jsonl and re-run to retry)")
        write_jsonl(out_dir / f"{args.split}.jsonl", tags)
        n_dev = sum(t["devops"] for t in tags)
        print(f"wrote {len(tags)} tags -> {out_dir / f'{args.split}.jsonl'}; DevOps: {n_dev} "
              f"({100 * n_dev / max(len(tags), 1):.0f} %)")
        return
    preds, n_bad, n_labels, n_escapes = [], 0, 0, 0
    for row in rows:
        samples = sorted(by_id.get(row["example_id"], []), key=lambda r: r["sample"])
        if not samples:
            print(f"  missing: {row['example_id']} (re-run the command to retry)")
            continue
        n_bad += sum(not s["parse_ok"] for s in samples)
        labels, escapes = count_repairs(samples)
        n_labels += labels
        n_escapes += escapes
        if len(samples) == 1:
            s = samples[0]
            pred = {k: s[k] for k in ("risk_severity", "risk_domains", "risk_drivers")}
        else:
            pred = aggregate(samples)
        pred["example_id"] = row["example_id"]
        if args.method == "s1":
            pred["factors"] = samples[0].get("factors")
        if args.method == "policy":
            pred["intervention"], pred["intervention_votes"] = vote_intervention(samples)
        preds.append(pred)
    pred_path = out_dir / f"{args.split}.jsonl"
    write_jsonl(pred_path, preds)
    print(f"wrote {len(preds)} predictions -> {pred_path}")
    print(f"unparseable answers: {n_bad} (fell back to severity 1 / No Material ...); "
          f"answers needing label repair: {n_labels}; JSON escape repair: {n_escapes}")
    if len(preds) < len(rows):
        print("Some examples are missing - re-run the same command to fill them in.")


if __name__ == "__main__":
    main()

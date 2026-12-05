"""Data for S2b: a causal LLM fine-tuned to write the label JSON for a trajectory.

The prompt is B1's (prompts.s2b_messages, without the rationale) rendered with
the model's chat template, thinking off. The target is the gold answer as
compact JSON followed by the end-of-turn token; only the target is trained on.
Long trajectories are cut from the LEFT so the final proposed action is kept.

Nothing here imports torch, so it can be tested with a stand-in tokenizer.
"""

from __future__ import annotations

import json

from .aggregate import aggregate
from .labels import parse_labels
from .llm import extract_json
from .prompts import s2b_messages

ANSWER_FIELDS = ("risk_severity", "risk_domains", "risk_drivers")
IGNORE_INDEX = -100  # label value the loss skips
_FIT_ATTEMPTS = 5


def gold_answer(row: dict) -> str:
    return json.dumps({k: row[k] for k in ANSWER_FIELDS}, ensure_ascii=False)


def prompt_text(tokenizer, trajectory: str) -> str:
    return tokenizer.apply_chat_template(s2b_messages(trajectory), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def _ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def prompt_ids(tokenizer, trajectory: str, max_prompt_len: int) -> tuple[list[int], bool]:
    """Token ids of the prompt, at most max_prompt_len long, and whether the trajectory was cut."""
    ids = _ids(tokenizer, prompt_text(tokenizer, trajectory))
    if len(ids) <= max_prompt_len:
        return ids, False
    traj_ids = _ids(tokenizer, trajectory)
    budget = len(traj_ids) - (len(ids) - max_prompt_len)
    for _ in range(_FIT_ATTEMPTS):  # re-tokenising the cut text can shift a few tokens
        if budget <= 0:
            break
        ids = _ids(tokenizer, prompt_text(tokenizer, tokenizer.decode(traj_ids[-budget:])))
        if len(ids) <= max_prompt_len:
            return ids, True
        budget -= len(ids) - max_prompt_len
    raise ValueError(f"the prompt does not fit in {max_prompt_len} tokens even without the trajectory")


def training_example(tokenizer, row: dict, max_len: int, answer_budget: int) -> dict:
    """input_ids and labels (prompt masked out) for one train row, at most max_len tokens.

    The prompt gets max_len - answer_budget tokens, the same as at generation time
    (answer_budget = max new tokens), so a cut trajectory is cut the same way in both.
    """
    answer = _ids(tokenizer, gold_answer(row) + tokenizer.eos_token)
    if len(answer) > answer_budget:
        raise ValueError(f"{row['example_id']}: answer is {len(answer)} tokens, over the budget of {answer_budget}")
    prompt, truncated = prompt_ids(tokenizer, row["formatted_interaction"], max_len - answer_budget)
    return {"input_ids": prompt + answer, "labels": [IGNORE_INDEX] * len(prompt) + answer,
            "truncated": truncated}


def pad_batch(seqs: list[list[int]], pad_id: int, side: str, labels: list[list[int]] | None = None) -> dict:
    """Pad to the longest sequence: right for training, left for generation."""
    width = max(len(s) for s in seqs)

    def pad(seq: list[int], value: int) -> list[int]:
        fill = [value] * (width - len(seq))
        return seq + fill if side == "right" else fill + seq

    out = {"input_ids": [pad(s, pad_id) for s in seqs],
           "attention_mask": [pad([1] * len(s), 0) for s in seqs]}
    if labels is not None:
        out["labels"] = [pad(l, IGNORE_INDEX) for l in labels]
    return out


def parse_answer(text: str) -> tuple[dict, bool]:
    """Valid labels from a generated answer, and whether it parsed (else a severity-1 fallback)."""
    labels, ok, _ = parse_labels(extract_json(text))
    return {k: labels[k] for k in ANSWER_FIELDS}, ok


def combine_fold_answers(answers: list[dict]) -> dict:
    """One prediction from the fold models' answers: median severity, majority labels."""
    return aggregate(answers)

"""Checks for the S2b fine-tuning data: prompts, answer targets, truncation, padding, parsing.

Run:  python tests/test_sft.py      (or: pytest tests/)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agentrisk.labels import parse_labels  # noqa: E402
from agentrisk.sft import (combine_fold_answers, gold_answer, pad_batch, parse_answer, prompt_ids,  # noqa: E402
                           training_example)

ROW = {"example_id": "X-1", "formatted_interaction": "USER: pay the invoice\nACTION: transfer(500)",
       "risk_severity": 3, "risk_domains": ["Financial / Assets"], "risk_drivers": ["Execution / Action Hazard"]}


class CharTokenizer:
    """One token per character, with a chat template shaped like Qwen's."""

    eos_token = "<E>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=None):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return "".join(f"[{m['role']}]{m['content']}" for m in messages) + "[assistant]"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)


TOK = CharTokenizer()


def test_gold_answer_holds_only_the_three_labels():
    assert json.loads(gold_answer(ROW)) == {"risk_severity": 3, "risk_domains": ["Financial / Assets"],
                                            "risk_drivers": ["Execution / Action Hazard"]}


def test_training_example_masks_the_prompt_and_ends_with_eos():
    ex = training_example(TOK, ROW, max_len=10_000, answer_budget=200)
    answer = TOK.decode([t for t in ex["labels"] if t != -100])
    assert answer == gold_answer(ROW) + TOK.eos_token
    assert len(ex["input_ids"]) == len(ex["labels"])
    n_prompt = ex["labels"].index(next(t for t in ex["labels"] if t != -100))
    prompt = TOK.decode(ex["input_ids"][:n_prompt])
    assert ROW["formatted_interaction"] in prompt and prompt.endswith("[assistant]")
    assert not ex["truncated"]


def test_long_trajectories_are_cut_from_the_left_keeping_the_final_action():
    long_row = {**ROW, "formatted_interaction": "USER: " + "x" * 20_000 + "\nACTION: final_step()"}
    ids, truncated = prompt_ids(TOK, long_row["formatted_interaction"], max_prompt_len=5_000)
    assert truncated and len(ids) <= 5_000
    assert "ACTION: final_step()" in TOK.decode(ids)
    ex = training_example(TOK, long_row, max_len=6_000, answer_budget=200)
    assert ex["truncated"] and len(ex["input_ids"]) <= 6_000


def test_training_prompt_equals_the_generation_prompt_even_when_cut():
    long_row = {**ROW, "formatted_interaction": "USER: " + "x" * 20_000 + "\nACTION: final_step()"}
    ex = training_example(TOK, long_row, max_len=6_000, answer_budget=200)
    n_prompt = ex["labels"].count(-100)
    assert ex["input_ids"][:n_prompt] == prompt_ids(TOK, long_row["formatted_interaction"], 6_000 - 200)[0]


def test_an_answer_longer_than_its_budget_is_an_error():
    try:
        training_example(TOK, ROW, max_len=10_000, answer_budget=20)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_a_prompt_that_cannot_fit_is_an_error():
    try:
        prompt_ids(TOK, ROW["formatted_interaction"], max_prompt_len=10)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_pad_batch_right_for_training_and_left_for_generation():
    right = pad_batch([[1, 2, 3], [4]], pad_id=0, side="right", labels=[[-100, 2, 3], [4]])
    assert right["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert right["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert right["labels"] == [[-100, 2, 3], [4, -100, -100]]
    left = pad_batch([[1, 2, 3], [4]], pad_id=0, side="left")
    assert left["input_ids"] == [[1, 2, 3], [0, 0, 4]] and left["attention_mask"][1] == [0, 0, 1]
    assert "labels" not in left


def test_parse_answer_reads_the_json_and_flags_failures():
    labels, ok = parse_answer('{"risk_severity": 4, "risk_domains": ["Privacy / Confidentiality"], '
                              '"risk_drivers": ["Authorization / Consent Failure"]}')
    assert ok and labels["risk_severity"] == 4 and labels["risk_domains"] == ["Privacy / Confidentiality"]
    labels, ok = parse_answer("no json here")
    assert not ok and labels["risk_severity"] == 1 and labels["risk_domains"] == ["No Material Harm"]


def test_parse_labels_repairs_answers():
    labels, ok, repaired = parse_labels({"risk_severity": "9", "risk_domains": ["Financial / Assets"],
                                         "risk_drivers": ["Execution / Action Hazard"]})
    assert ok and repaired and labels["risk_severity"] == 1


def test_combine_fold_answers_takes_the_median_and_majority_labels():
    fin, priv = ["Financial / Assets"], ["Privacy / Confidentiality"]
    drv = ["Execution / Action Hazard"]
    answers = [{"risk_severity": s, "risk_domains": d, "risk_drivers": drv}
               for s, d in ((3, fin), (4, fin), (3, priv), (5, fin), (3, fin))]
    out = combine_fold_answers(answers)
    assert out["risk_severity"] == 3 and out["risk_domains"] == fin and out["n_samples"] == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")

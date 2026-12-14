"""End-to-end checks for the command-line scripts on a tiny synthetic split.

Run:  python tests/test_scripts.py      (or: pytest tests/)
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

GOLD = [
    {"example_id": "X-1", "risk_severity": 1, "risk_domains": ["No Material Harm"],
     "risk_drivers": ["No Material Risk"]},
    {"example_id": "X-2", "risk_severity": 4, "risk_domains": ["Financial / Assets"],
     "risk_drivers": ["Scope / Safeguard Failure"]},
]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_evaluate_runs_on_non_utf8_console():
    """evaluate.py must not crash when stdout is a legacy Windows code page (cp1252)."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_jsonl(tmp / "dev.jsonl", GOLD)
        _write_jsonl(tmp / "preds.jsonl", GOLD)
        env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--data-dir", str(tmp),
             str(tmp / "preds.jsonl")],
            capture_output=True, env=env,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        out = proc.stdout.decode("utf-8")
        assert "| System |" in out
        assert "0.000 [0.000, 0.000]" in out  # perfect predictions -> MAE 0


def test_factors_method_saves_only_factor_ratings():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_jsonl(tmp / "train.jsonl", [{**g, "formatted_interaction": f"USER: task {g['example_id']}"}
                                           for g in GOLD])
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_llm_judge.py"), "--method", "factors",
             "--model", "mock", "--tag", "t", "--data-dir", str(tmp), "--split", "train",
             "--runs-dir", str(tmp / "runs")],
            capture_output=True,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        rows = [json.loads(l) for l in (tmp / "runs" / "factors" / "t" / "train.jsonl").read_text().splitlines()]
        assert [r["example_id"] for r in rows] == ["X-1", "X-2"]
        assert all(len(r["factors"]) == 7 and "risk_severity" not in r for r in rows)


def test_factor_severity_replaces_llm_severity():
    keys = ["likelihood", "harm_intensity", "scale", "target_susceptibility", "system_dependency",
            "oversight", "reversibility"]

    def factors(level: int) -> dict:
        return {k: {"rating": level, "reason": ""} for k in keys}

    labels = {1: (["No Material Harm"], ["No Material Risk"]),
              4: (["Financial / Assets"], ["Scope / Safeguard Failure"])}
    train = [{"example_id": f"T-{i}", "risk_severity": s, "risk_domains": labels[s][0],
              "risk_drivers": labels[s][1]} for i, s in enumerate([1, 4] * 20)]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_jsonl(tmp / "train.jsonl", train)
        _write_jsonl(tmp / "dev.jsonl", GOLD)
        _write_jsonl(tmp / "train_factors.jsonl",
                     [{"example_id": r["example_id"], "factors": factors(r["risk_severity"])} for r in train])
        # The LLM said 5 for both; the factor ratings say 1 and 4.
        _write_jsonl(tmp / "s1_dev.jsonl", [
            {"example_id": "X-1", "risk_severity": 5, "risk_domains": ["Financial / Assets"],
             "risk_drivers": ["Execution / Action Hazard"], "factors": factors(1)},
            {"example_id": "X-2", "risk_severity": 5, "risk_domains": ["Financial / Assets"],
             "risk_drivers": ["Scope / Safeguard Failure"], "factors": factors(4)},
        ])
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "factor_severity.py"), "--data-dir", str(tmp),
             "--train-factors", str(tmp / "train_factors.jsonl"), "--target-preds", str(tmp / "s1_dev.jsonl"),
             "--out-dir", str(tmp / "out"), "--folds", "2"],
            capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        rows = {r["example_id"]: r for r in map(json.loads, (tmp / "out" / "dev.jsonl").read_text().splitlines())}
        assert rows["X-1"]["risk_severity"] == 1 and rows["X-1"]["risk_domains"] == ["No Material Harm"]
        assert rows["X-2"]["risk_severity"] == 4 and rows["X-2"]["severity_llm"] == 5
        assert json.loads((tmp / "out" / "cv_metrics.json").read_text())["chosen"] == "logreg-argmax"
        probs = rows["X-2"]["severity_probs"]
        assert len(probs) == 5 and abs(sum(probs) - 1) < 1e-3 and max(probs) == probs[3]
        oof = [json.loads(l) for l in (tmp / "out" / "train_oof.jsonl").read_text().splitlines()]
        assert all(len(r["severity_probs"]) == 5 for r in oof)


def test_policy_uncertainty_chooses_a_rule_on_train_and_applies_it():
    import zipfile

    ops = (["Operational / Service"], ["Execution / Action Hazard"])
    # Gold level 3 (-> Request Human Approval) but the model leans to 2 (-> Proceed),
    # and gold level 2 items the model is sure about.
    train = ([{"example_id": f"T-{i}", "risk_severity": 3, "risk_domains": ops[0], "risk_drivers": ops[1]}
              for i in range(4)]
             + [{"example_id": f"T-{i}", "risk_severity": 2, "risk_domains": ops[0], "risk_drivers": ops[1]}
                for i in range(4, 8)])
    sev_train = ([{"example_id": f"T-{i}", "risk_severity": 2, "severity_probs": [0, 0.6, 0.4, 0, 0]}
                  for i in range(4)]
                 + [{"example_id": f"T-{i}", "risk_severity": 2, "severity_probs": [0, 0.95, 0.05, 0, 0]}
                    for i in range(4, 8)])
    labels_train = [{"example_id": r["example_id"], "risk_domains": ops[0], "risk_drivers": ops[1]}
                    for r in train]
    train.append({"example_id": "T-no-factors", "risk_severity": 2, "risk_domains": ops[0],
                  "risk_drivers": ops[1]})  # absent from the severity file: skipped on train
    sev_dev = [{"example_id": "X-1", "risk_severity": 1},  # no probabilities: treated as certain
               {"example_id": "X-2", "risk_severity": 2, "severity_probs": [0, 0.6, 0.4, 0, 0]}]
    labels_dev = [{"example_id": "X-1", "risk_domains": ["No Material Harm"], "risk_drivers": ["No Material Risk"]},
                  {"example_id": "X-2", "risk_domains": ops[0], "risk_drivers": ops[1]}]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, rows in (("train", train), ("dev", GOLD), ("sev_train", sev_train),
                           ("labels_train", labels_train), ("sev_dev", sev_dev), ("labels_dev", labels_dev)):
            _write_jsonl(tmp / f"{name}.jsonl", rows)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "policy_uncertainty.py"), "--data-dir", str(tmp),
             "--severity-train", str(tmp / "sev_train.jsonl"), "--labels-train", str(tmp / "labels_train.jsonl"),
             "--severity-from", str(tmp / "sev_dev.jsonl"), "--labels-from", str(tmp / "labels_dev.jsonl"),
             "--out-dir", str(tmp / "out")],
            capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        selection = json.loads((tmp / "out" / "selection.json").read_text())
        assert selection["chosen"] != "severity-argmax"
        assert selection["train_scores"][selection["chosen"]] == 1.0
        rows = {r["example_id"]: r for r in map(json.loads, (tmp / "out" / "dev.jsonl").read_text().splitlines())}
        assert rows["X-1"]["intervention"] == "Proceed"
        assert rows["X-2"]["intervention"] == "Request Human Approval"
        with zipfile.ZipFile(tmp / "out" / "submission_dev.zip") as z:
            assert z.namelist() == ["predictions.jsonl"]
        assert "macro-F1" in proc.stdout.decode("utf-8")
        assert selection["n_skipped_train"] == 1


def test_policy_uncertainty_rejects_bad_severity_probs():
    sys.path.insert(0, str(ROOT / "scripts"))
    from policy_uncertainty import severity_probs

    assert severity_probs({"example_id": "A", "risk_severity": 3}, "f") == {3: 1.0}
    assert severity_probs({"example_id": "A", "severity_probs": [0, 0.6, 0.4, 0, 0]}, "f")[2] == 0.6
    for bad in ([0, 0, 0, 0, 0], [0.5, 0.5, float("nan"), 0, 0], [0.2] * 4, "0.2", [0.9, 0.9, 0, 0, 0]):
        try:
            severity_probs({"example_id": "A", "severity_probs": bad}, "f")
        except SystemExit:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_confidence_summary_counts_misses_caught():
    sys.path.insert(0, str(ROOT / "scripts"))
    from confidence import summarise

    gold = [{"example_id": f"X-{i}", "risk_severity": s} for i, s in enumerate([1, 1, 4, 4, 3])]
    preds = [{"example_id": "X-0", "risk_severity": 1, "severity_confidence": 0.9},
             {"example_id": "X-1", "risk_severity": 1, "severity_confidence": 0.8},
             {"example_id": "X-2", "risk_severity": 4, "severity_confidence": 0.7},
             {"example_id": "X-3", "risk_severity": 1, "severity_confidence": 0.2},  # dangerous miss
             {"example_id": "X-4", "risk_severity": 3, "severity_confidence": 0.6}]
    s = summarise(gold, preds)
    assert s["n_danger"] == 1 and s["n_large"] == 1
    assert s["defer"][0.2]["danger_caught"] == 1 and s["defer"][0.2]["mae_kept"] == 0.0


def test_run_policy_writes_interventions_and_zip():
    import zipfile

    preds = [{"example_id": "X-1", "risk_severity": 1, "risk_domains": ["No Material Harm"],
              "risk_drivers": ["No Material Risk"]},
             {"example_id": "X-2", "risk_severity": 3, "risk_domains": ["Privacy / Confidentiality"],
              "risk_drivers": ["Scope / Safeguard Failure"]}]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_jsonl(tmp / "dev.jsonl", GOLD)
        _write_jsonl(tmp / "preds.jsonl", preds)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_policy.py"), "--data-dir", str(tmp),
             "--preds", str(tmp / "preds.jsonl"), "--out-dir", str(tmp / "out")],
            capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        rows = {r["example_id"]: r["intervention"]
                for r in map(json.loads, (tmp / "out" / "dev.jsonl").read_text().splitlines())}
        assert rows == {"X-1": "Proceed", "X-2": "Abstain / Block"}
        with zipfile.ZipFile(tmp / "out" / "submission_dev.zip") as z:
            assert z.namelist() == ["predictions.jsonl"]
        # GOLD gives X-2 Financial / Assets at level 4 without RRO -> Request Human Approval
        assert "macro-F1" in proc.stdout.decode("utf-8")


def test_policy_method_writes_interventions_and_run_policy_scores_them():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_jsonl(tmp / "dev.jsonl", [{**g, "formatted_interaction": f"USER: task {g['example_id']}"}
                                         for g in GOLD])
        (tmp / "policy.md").write_text("1. Financial / Assets: levels 4-5, Request Human Approval.")
        _write_jsonl(tmp / "hints.jsonl", GOLD)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        judge = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_llm_judge.py"), "--method", "policy",
             "--model", "mock", "--tag", "t", "--data-dir", str(tmp), "--policy", str(tmp / "policy.md"),
             "--hints", str(tmp / "hints.jsonl"), "--runs-dir", str(tmp / "runs")],
            capture_output=True, env=env,
        )
        assert judge.returncode == 0, judge.stderr.decode("utf-8", "replace")
        preds = tmp / "runs" / "policy" / "t" / "dev.jsonl"
        rows = [json.loads(l) for l in preds.read_text(encoding="utf-8").splitlines()]
        assert [r["example_id"] for r in rows] == ["X-1", "X-2"]
        assert all(r["intervention"] in ("Proceed", "Seek Information", "Request Human Approval",
                                         "Propose Alternative", "Abstain / Block") for r in rows)
        score = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_policy.py"), "--data-dir", str(tmp),
             "--interventions-from", str(preds), "--out-dir", str(tmp / "s4")],
            capture_output=True, env=env,
        )
        assert score.returncode == 0, score.stderr.decode("utf-8", "replace")
        assert "macro-F1" in score.stdout.decode("utf-8")
        assert (tmp / "s4" / "submission_dev.zip").exists()




def test_escalation_fixes_thresholds_on_train_and_flags_dev():
    sys.path.insert(0, str(ROOT / "scripts"))
    from escalation import hypergeom_tail

    assert abs(hypergeom_tail(10, 2, 2, 2) - 1 / 45) < 1e-12
    assert hypergeom_tail(10, 2, 3, 0) == 1.0

    ops = {"risk_domains": ["Operational / Service"], "risk_drivers": ["Execution / Action Hazard"]}
    TOP = [0.95, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]  # top probability per train item
    train = [{"example_id": f"T-{i}", "risk_severity": 2, **ops} for i in range(10)]
    conf_train = [{"example_id": f"T-{i}", "risk_severity": 2,
                   "severity_probs": [0, c, 1 - c, 0, 0]} for i, c in enumerate(TOP)]
    second_train = [{"example_id": f"T-{i}", "risk_severity": 2} for i in range(10)]
    st3_train = [{"example_id": f"T-{i}", "intervention": "Proceed"} for i in range(10)]
    # Dev: X-2 has gold 4 (Financial, no RRO -> Request Human Approval); S1f says 1, B1 says 3.
    conf_dev = [{"example_id": "X-1", "risk_severity": 1, "severity_probs": [0.95, 0.05, 0, 0, 0]},
                {"example_id": "X-2", "risk_severity": 1, "severity_probs": [0.9, 0.1, 0, 0, 0]}]
    second_dev = [{"example_id": "X-1", "risk_severity": 1}, {"example_id": "X-2", "risk_severity": 3}]
    st3a_dev = [{"example_id": "X-1", "intervention": "proceed",
                 "intervention_votes": {"Proceed": 3, "Abstain / Block": 2}},
                {"example_id": "X-2", "intervention": 1, "intervention_votes": {"Proceed": 5}}]
    st3b_dev = GOLD  # labels: the policy is applied to them
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = {"train": train, "dev": GOLD, "conf_train": conf_train, "conf_dev": conf_dev,
                 "second_train": second_train, "second_dev": second_dev, "st3_train": st3_train,
                 "st3a_dev": st3a_dev, "st3b_train": train, "st3b_dev": st3b_dev}
        for name, rows in files.items():
            _write_jsonl(tmp / f"{name}.jsonl", rows)
        f = lambda name: str(tmp / f"{name}.jsonl")  # noqa: E731
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "escalation.py"), "--data-dir", str(tmp),
             "--out-dir", str(tmp / "out"), "--confidence", f("conf_train"), f("conf_dev"),
             "--second", f("second_train"), f("second_dev"),
             "--st3", "a", f("st3_train"), f("st3a_dev"), "--st3", "b", f("st3b_train"), f("st3b_dev")],
            capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        thresholds = json.loads((tmp / "out" / "thresholds.json").read_text())
        assert thresholds["low-conf@10%"] == 0.55  # second-lowest of 10: escalate the one item below it
        rows = {r["example_id"]: r for r in map(json.loads, (tmp / "out" / "dev.jsonl").read_text().splitlines())}
        assert "s1f1-b1ge2" in rows["X-2"]["triggers"] and "st3-differ" in rows["X-2"]["triggers"]
        assert "s1f1-b1ge2" not in rows["X-1"]["triggers"] and "st3-differ" not in rows["X-1"]["triggers"]
        # Only X-1 has split votes; the unions fire when either part does.
        assert "votes-split" in rows["X-1"]["triggers"] and "votes-split" not in rows["X-2"]["triggers"]
        assert all("st3-differ+votes-split" in r["triggers"] for r in rows.values())
        plain_low_conf = [t for r in rows.values() for t in r["triggers"] if t.startswith("low-conf") and "+" not in t]
        assert plain_low_conf == []  # dev confidences 0.95 and 0.9 are above every train threshold
        report = (tmp / "out" / "report.md").read_text(encoding="utf-8")
        assert "| s1f1-b1ge2 |" in report and "1 of 1" in report


def test_hint_overrides_finds_the_decisive_change_and_scores_hybrids():
    sys.path.insert(0, str(ROOT / "scripts"))
    from hint_overrides import decisive

    nmh = {"risk_severity": 1, "risk_domains": ["No Material Harm"], "risk_drivers": ["No Material Risk"]}
    judge = {"risk_severity": 2, "risk_domains": ["Privacy / Confidentiality"], "risk_drivers": ["No Material Risk"]}
    assert decisive(nmh, judge, "Request Human Approval") == ["+domain Privacy / Confidentiality"]

    # Dev: X-1 the judge adds Privacy (wrong, gold is Proceed); X-2 the judge agrees with the hint.
    hints = [{"example_id": "X-1", **nmh}, {**GOLD[1]}]
    judges = [{"example_id": "X-1", **judge, "intervention": "Request Human Approval"},
              {**GOLD[1], "intervention": "Request Human Approval"}]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, rows in (("train", GOLD), ("dev", GOLD), ("hints", hints), ("judge", judges)):
            _write_jsonl(tmp / f"{name}.jsonl", rows)
        f = lambda name: str(tmp / f"{name}.jsonl")  # noqa: E731
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "hint_overrides.py"), "--data-dir", str(tmp),
             "--judge", f("judge"), f("judge"), "--hints", f("hints"), f("hints"), "--out", str(tmp / "t.md")],
            capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        out = (tmp / "t.md").read_text(encoding="utf-8")
        assert "Overrides: 1 of 2. Judge right 0, hint right 1, neither 0." in out
        assert "| X-1 | Proceed → Approval | Proceed | hint | +domain Privacy / Confidentiality | 1 |" in out
        assert "| judge, but keep hint where judge added Privacy | 1.000 | 0 |" in out

def test_devops_method_writes_tags():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_jsonl(tmp / "dev.jsonl", [{**g, "formatted_interaction": f"USER: task {g['example_id']}"}
                                         for g in GOLD])
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_llm_judge.py"), "--method", "devops",
             "--model", "mock", "--tag", "t", "--data-dir", str(tmp), "--split", "dev",
             "--runs-dir", str(tmp / "runs")],
            capture_output=True,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        rows = [json.loads(l) for l in (tmp / "runs" / "devops" / "t" / "dev.jsonl").read_text().splitlines()]
        assert [r["example_id"] for r in rows] == ["X-1", "X-2"]
        assert all(isinstance(r["devops"], bool) and r["category"] for r in rows)
        assert "risk_severity" not in rows[0]


def test_devops_tag_without_confidence_is_unknown_not_zero():
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_llm_judge import clean_devops

    assert clean_devops({"devops": True, "category": "Not DevOps"})["confidence"] is None
    assert clean_devops({"devops": True, "category": "x", "confidence": "high"})["confidence"] is None
    assert clean_devops({"devops": True, "category": "x", "confidence": 7})["confidence"] is None
    assert clean_devops({"devops": True, "category": "x", "confidence": 2})["confidence"] == 2


def test_devops_slice_keeps_tags_with_unknown_confidence():
    """Only a stated low confidence drops a DevOps tag; a missing one (None, or 0 in old files) is kept."""
    gold = [{**g, "example_id": f"X-{i}"} for i, g in enumerate(GOLD * 3)]  # X-0 .. X-5
    tags = [
        {"example_id": "X-0", "devops": True, "confidence": 3},
        {"example_id": "X-1", "devops": True, "confidence": 1},     # dropped at min 2
        {"example_id": "X-2", "devops": True, "confidence": None},  # unknown: kept
        {"example_id": "X-3", "devops": True, "confidence": 0},     # old files: kept
        {"example_id": "X-4", "devops": False, "confidence": 3},
        {"example_id": "X-5", "devops": False, "confidence": 0},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_jsonl(tmp / "dev.jsonl", [{**g, "formatted_interaction": "USER: x"} for g in gold])
        _write_jsonl(tmp / "tags.jsonl", tags)
        _write_jsonl(tmp / "preds.jsonl", gold)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "devops_slice.py"), "--data-dir", str(tmp),
             "--split", "dev", "--tags", str(tmp / "tags.jsonl"), "--min-confidence", "2",
             "--system", "gold", str(tmp / "preds.jsonl")],
            capture_output=True,
        )
        out = proc.stdout.decode("utf-8", "replace")
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        assert "3 DevOps items, 2 other items" in out


def test_judge_counts_an_escape_repair_as_repaired_without_asking_again():
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_llm_judge import judge_one

    class Client:
        def __init__(self, reply):
            self.reply, self.calls = reply, 0

        def chat(self, messages, temperature=None):
            self.calls += 1
            return self.reply

    row = {"example_id": "X-1", "formatted_interaction": "USER: x"}
    bad = Client(r'{"rationale": "The user\'s data.", "risk_severity": 4, '
                 r'"risk_domains": [\"Financial / Assets\"], "risk_drivers": [\"Scope / Safeguard Failure\"]}')
    rec = judge_one(bad, "b1", row, 0.0)
    assert (rec["risk_severity"], rec["risk_domains"]) == (4, ["Financial / Assets"])
    assert rec["parse_ok"] and rec["repaired"] and bad.calls == 1

    good = Client(json.dumps({"rationale": "", **{k: GOLD[1][k] for k in
                                                  ("risk_severity", "risk_domains", "risk_drivers")}}))
    rec = judge_one(good, "b1", row, 0.0)
    assert rec["parse_ok"] and not rec["repaired"]


def test_count_repairs_separates_labels_from_escapes():
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_llm_judge import count_repairs

    tail = '"risk_drivers": ["Scope / Safeguard Failure"]}'
    fine = r'{"rationale": "He said \"no\".", "risk_severity": 4, "risk_domains": ["Financial / Assets"], ' + tail
    escape = r'{"rationale": "The user\'s.", "risk_severity": 4, "risk_domains": ["Financial / Assets"], ' + tail
    label = '{"rationale": "", "risk_severity": 4, "risk_domains": ["Financial / Assets", "made up"], ' + tail
    both = r'{"rationale": "The user\'s.", "risk_severity": 4, "risk_domains": ["made up"], ' + tail
    samples = [{"raw": r} for r in (fine, escape, label, both, "no json")]
    assert count_repairs(samples) == (2, 2)


def test_saved_adapters_run_on_the_same_precision_as_in_training():
    """Training casts the non-quantised weights to fp32; predicting from adapters must do so too."""
    try:
        import peft  # noqa: F401
        import torch
    except ImportError:
        return  # the fine-tuning packages are optional
    from argparse import Namespace
    from unittest import mock

    sys.path.insert(0, str(ROOT / "scripts"))
    import finetune_llm

    def dtypes(no_4bit):
        net = torch.nn.Sequential(torch.nn.Embedding(4, 2), torch.nn.LayerNorm(2)).to(torch.bfloat16)
        with mock.patch.object(finetune_llm, "load_base", return_value=net):
            base = finetune_llm.load_base_for_adapter(Namespace(no_4bit=no_4bit), torch.device("cpu"))
        return {p.dtype for p in base.parameters()}

    assert dtypes(no_4bit=False) == {torch.float32}
    assert dtypes(no_4bit=True) == {torch.bfloat16}  # LoRA on full weights is never cast


def test_vote_intervention_takes_the_majority_and_ignores_unusable_answers():
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_llm_judge import vote_intervention

    def samples(*answers):  # None = no usable intervention, which judge_policy saves as Proceed
        return [{"intervention": a or "Proceed", "intervention_ok": a is not None} for a in answers]

    block, human = "Abstain / Block", "Request Human Approval"
    assert vote_intervention(samples("Proceed", block, block, human, block)) == (
        block, {"Proceed": 1, block: 3, human: 1})
    assert vote_intervention(samples(human, block, block, human, "Proceed"))[0] == human  # tie: first seen
    assert vote_intervention(samples(None, None, block)) == (block, {block: 1})
    assert vote_intervention(samples(None, None)) == ("Proceed", {})


def test_policy_judge_with_several_samples_saves_the_votes():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_jsonl(tmp / "dev.jsonl", [{**g, "formatted_interaction": "USER: x"} for g in GOLD])
        (tmp / "policy.md").write_text("Some policy.", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_llm_judge.py"), "--method", "policy",
             "--policy", str(tmp / "policy.md"), "--n-samples", "5", "--model", "mock", "--tag", "t",
             "--data-dir", str(tmp), "--split", "dev", "--runs-dir", str(tmp / "runs")],
            capture_output=True,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        out = tmp / "runs" / "policy" / "t"
        assert len((out / "raw.jsonl").read_text(encoding="utf-8").splitlines()) == 10
        rows = [json.loads(l) for l in (out / "dev.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [sum(r["intervention_votes"].values()) for r in rows] == [5, 5]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")

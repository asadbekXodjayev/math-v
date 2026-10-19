"""scripts/error_analysis.py: the automatic error taxonomy (RESEARCH_DESIGN.md §5), generated from eval records."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
S = 1_000
KEY = "mat_mul|a11=5,a12=4,a21=3,a22=1,b11=1,b12=9,b21=3,b22=1"   # AB = [[17, 49], [6, 28]]


@pytest.fixture
def ea(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("error_analysis_under_test", ROOT / "scripts" / "error_analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(mod, "ART", tmp_path / "artifacts")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "p2_budget.json").write_text(json.dumps({"S": S}), encoding="utf-8")
    yield mod
    sys.modules.pop("error_analysis_under_test", None)


def run(ea, arm, seed, split, records, n=128_000):
    d = ea.RUNS / f"{arm}-s{seed}-n{n}-st{S}"
    (d / "eval").mkdir(parents=True, exist_ok=True)
    (d / "eval" / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (d / "eval.json").write_text("{}", encoding="utf-8")   # written last, as eval_run does


def r(error, template="arith_integer", family="F-int", key="k", pred=None):
    return {"key": key, "template": template, "family": family, "error": error, "pred_answer": pred,
            "correct": error == "correct"}


def test_the_error_mix_pools_finished_seeds_and_covers_every_category(ea):
    run(ea, "ref", 0, "test_id_unseen", [r("correct"), r("scratchpad_error")])
    run(ea, "ref", 1, "test_id_unseen", [r("correct"), r("truncated")])
    mix = ea.error_mix([ea.records(f"ref-s{s}-n128000-st{S}", "test_id_unseen") for s in (0, 1)])
    assert mix["n"] == 4 and mix["share"]["correct"] == 0.5 and mix["share"]["truncated"] == 0.25
    assert set(mix["share"]) == set(ea.ERRORS) and sum(mix["share"].values()) == pytest.approx(1.0)


def test_the_categories_are_the_evals_own(ea):
    """The script restates them so it never imports torch (~0.6 GB of host RAM while a run trains)."""
    from mathgen.eval.run import ERRORS
    assert ea.ERRORS == ERRORS


def test_mat_mul_gold_comes_from_the_operands_in_the_key(ea):
    assert ea.mat_mul_gold(KEY) == [[17, 49], [6, 28]]


def test_the_mat_mul_diagnostic_separates_the_row_stated_in_the_hints(ea):
    """§5: c11/c12 appear in the hints, c21/c22 do not."""
    recs = [r("wrong", "mat_mul", "F-mat", KEY, "[[17, 49], [7, 28]]"),     # row 1 right, c21 wrong
            r("correct", "mat_mul", "F-mat", KEY, "[[17, 49], [6, 28]]"),
            r("format", "mat_mul", "F-mat", KEY, None),                     # no matrix: all four wrong
            r("correct", "arith_integer")]                                  # other templates ignored
    d = ea.mat_mul_diagnostic([recs])
    assert d["n"] == 3
    assert d["row1"] == pytest.approx(4 / 6) and d["row2"] == pytest.approx(3 / 6)


def test_main_writes_the_error_tables(ea):
    run(ea, "ref", 0, "test_id_unseen", [r("correct"), r("copy_error"),
                                         r("correct", "mat_mul", "F-mat", KEY, "[[17, 49], [6, 28]]")])
    ea.main()
    md = (ea.ART / "error_tables.md").read_text(encoding="utf-8")
    assert "## Error mix: test_id_unseen" in md and "| ref | 128,000 | 0 | 3 |" in md and "mat_mul" in md


def test_a_run_being_re_evaluated_is_left_out(ea):
    import os
    run(ea, "ref", 0, "test_id_unseen", [r("correct")])
    d = ea.RUNS / f"ref-s0-n128000-st{S}"
    later = (d / "eval.json").stat().st_mtime + 10
    os.utime(d / "eval" / "test_id_unseen.jsonl", (later, later))
    assert ea.records(f"ref-s0-n128000-st{S}", "test_id_unseen") is None

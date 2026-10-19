"""scripts/analyze.py: generated M9 tables from the run directories; nothing typed in by hand."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
S = 1_000


@pytest.fixture
def an(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("analyze_under_test", ROOT / "scripts" / "analyze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(mod, "ART", tmp_path / "artifacts")
    monkeypatch.setattr(mod, "RESULTS", tmp_path / "results")
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "p2_budget.json").write_text(json.dumps({"S": S}), encoding="utf-8")
    (tmp_path / "artifacts" / "p4_seed_variance.json").write_text(json.dumps({"S": S, "sesoi": 0.02}),
                                                                   encoding="utf-8")
    yield mod
    sys.modules.pop("analyze_under_test", None)


def run(an, arm, seed, n, primary, ood_longer, recall_m=(1, 1)):
    d = an.RUNS / f"{arm}-s{seed}-n{n}-st{S}"
    (d / "eval").mkdir(parents=True)
    splits = {"test_id_unseen": {"acc": primary}, "ood_longer": {"acc": ood_longer}, "block": {"acc": 0.4},
              "train_recall": {"acc": 0.99}}
    recs = [{"key": f"m{i}", "correct": bool(c), "template": "deriv_power", "family": "F-calc", "set": "M",
             "n_comp_steps": 1, "div_in": True, "div_out": True} for i, c in enumerate(recall_m)]
    (d / "eval" / "train_recall.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    # eval_run writes eval.json last; an older eval.json means a re-evaluation is under way
    (d / "eval.json").write_text(json.dumps({"primary_endpoint": primary, "splits": splits}), encoding="utf-8")


def test_the_arm_table_averages_finished_seeds_and_applies_the_h4b_collapse_rule(an):
    """§6: collapse = OOD-longer < 10% absolute, or < 25% of the arm's test-ID-unseen accuracy."""
    run(an, "ref", 0, 128_000, 0.90, 0.004)
    run(an, "ref", 1, 128_000, 0.94, 0.002)
    run(an, "char", 0, 128_000, 0.40, 0.12, recall_m=(1, 0))     # 12% >= 10% and >= 25% of 40%: no collapse
    rows = {(r["arm"], r["n"]): r for r in an.arm_rows(S)}
    ref = rows["ref", 128_000]
    assert ref["seeds"] == [0, 1] and ref["primary"] == pytest.approx(0.92) and ref["collapse"] is True
    assert rows["char", 128_000]["collapse"] is False and rows["char", 128_000]["recall_m"] == pytest.approx(0.5)
    assert ("gelu", 128_000) not in rows


def test_the_learning_curve_uses_the_core_seeds_at_every_n_and_reports_the_gain_per_doubling(an):
    for n, acc in ((2_000, 0.30), (8_000, 0.60), (32_000, 0.80), (128_000, 0.90)):
        for s in range(3):
            run(an, "ref", s, n, acc, 0.0)
    run(an, "ref", 3, 128_000, 0.10, 0.0)          # P4's extra seeds would bias N = 128K; not used
    curve = an.learning_curve(S)
    assert [(p["n"], round(p["primary"], 2)) for p in curve] == [(2_000, 0.3), (8_000, 0.6), (32_000, 0.8),
                                                                 (128_000, 0.9)]
    assert [round(p["gain_per_doubling"], 3) if p["gain_per_doubling"] is not None else None for p in curve] == \
        [None, 0.15, 0.1, 0.05]


def test_main_writes_json_csv_and_markdown_and_marks_a_partial_analysis(an):
    run(an, "ref", 0, 128_000, 0.9, 0.0)
    an.main(n_boot=100)
    out = json.loads((an.ART / "contrasts.json").read_text(encoding="utf-8"))
    assert out["complete"] is False and out["sesoi"] == 0.02
    csv = (an.RESULTS / "contrasts.csv").read_text(encoding="utf-8").splitlines()
    assert csv[0].startswith("id,hypothesis,status,delta") and len(csv) == 13
    md = (an.ART / "analysis_tables.md").read_text(encoding="utf-8")
    assert "PARTIAL" in md and "| C1 |" in md and "pending" in md
    assert "upper bound" in md and "get smaller later" not in md   # code review: the old note had Holm backwards
    assert csv[0].endswith("verdict_with_bootstrap_p,verdict_with_nested_ci")

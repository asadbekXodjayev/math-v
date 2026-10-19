"""scripts/figures.py: every figure is generated from artifacts and run files, and survives a partial grid.
Needs matplotlib, which lives in .venv-fig (requirements-figures.txt), not the training venv: skipped there."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
ROOT = Path(__file__).resolve().parents[1]
S = 1_000
NAMES = ["contrasts", "arms", "splits", "learning_curve", "error_mix", "loss_curves", "cost"]


@pytest.fixture
def fg(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("figures_under_test", ROOT / "scripts" / "figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runs, art = tmp_path / "runs", tmp_path / "artifacts"
    art.mkdir()
    for m in (mod, mod.analyze, mod.error_analysis):
        monkeypatch.setattr(m, "RUNS", runs)
    monkeypatch.setattr(mod, "ART", art)
    monkeypatch.setattr(mod, "OUT", tmp_path / "figures")
    (art / "p2_budget.json").write_text(json.dumps({"S": S}), encoding="utf-8")
    yield mod
    for name in ("figures_under_test", "analyze", "error_analysis"):
        sys.modules.pop(name, None)


def contrasts(done: dict | None = None) -> dict:
    out = {f"C{i}": {"hypothesis": "H", "contrast": "a - b", "status": "pending", "missing": ["x"]}
           for i in range(1, 13)}
    out |= done or {}
    return {"S": S, "sesoi": 0.02, "contrasts": out}


def test_forest_rows_keep_the_pre_registered_order_and_convert_to_pp(fg):
    c1 = {"hypothesis": "H1a", "contrast": "T-digit - T-bpe-num", "status": "done", "delta": 0.031,
          "per_seed": [0.03, 0.02, 0.043], "ci95": [0.01, 0.05], "ci90": [0.015, 0.045], "verdict": "effect",
          "as_predicted": True}
    rows = fg.forest_rows(contrasts({"C1": c1}))
    assert [r["id"] for r in rows] == [f"C{i}" for i in range(1, 13)]
    assert rows[0]["delta"] == pytest.approx(3.1) and rows[0]["ci90"] == pytest.approx([1.5, 4.5])
    assert rows[0]["verdict"] == "effect, as predicted" and rows[1]["done"] is False


def test_labels_name_the_arm_and_any_reduced_n(fg):
    assert fg.label("ref", 128_000) == "T-digit (REF)" and fg.label("ref", 2_000) == "T-digit (REF), N = 2K"


def test_every_figure_is_written_while_everything_is_pending(fg):
    (fg.ART / "contrasts.json").write_text(json.dumps(contrasts()), encoding="utf-8")
    paths = fg.main()
    assert sorted(p.name for p in paths) == sorted(f"{n}.{ext}" for n in NAMES for ext in ("png", "svg"))
    assert all(p.stat().st_size > 0 for p in paths)


def test_figures_draw_finished_runs(fg):
    for s in range(3):
        d = fg.RUNS / f"ref-s{s}-n128000-st{S}"
        (d / "eval").mkdir(parents=True)
        (d / "final.pt").write_bytes(b"")
        (d / "metrics.jsonl").write_text("".join(json.dumps({"step": t, "train_loss": 2 / t}) + "\n"
                                                 for t in (100, 200)), encoding="utf-8")
        (d / "train_stats.json").write_text(json.dumps({"train_wall_s": 1800}), encoding="utf-8")
        rec = {"key": "k", "correct": False, "template": "t", "family": "F-int", "set": "G", "error": "wrong",
               "pred_answer": "1"}
        for split in ("test_id_unseen", "block", "ood_longer"):
            (d / "eval" / f"{split}.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        splits = {k: {"acc": 0.5} for k in ("train_recall", "test_id_unseen", "block", "ood_same", "ood_longer")}
        (d / "eval.json").write_text(json.dumps({"primary_endpoint": 0.9, "splits": splits}), encoding="utf-8")
    (fg.ART / "contrasts.json").write_text(json.dumps(contrasts()), encoding="utf-8")
    assert len(fg.main()) == 2 * len(NAMES)
    assert fg.curve_points(S, "ref") == [(128_000, [90.0, 90.0, 90.0])]
    assert fg.mean_loss(S, "ref", 128_000, (0, 1, 2)) == ([100, 200], [0.02, 0.01])


def test_a_stale_contrasts_json_is_refused(fg):
    (fg.ART / "contrasts.json").write_text(json.dumps(contrasts() | {"S": 2_000}), encoding="utf-8")
    with pytest.raises(SystemExit, match="rerun scripts/analyze.py"):
        fg.main()

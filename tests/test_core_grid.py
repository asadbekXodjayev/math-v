"""scripts/core_grid.py: the 36 pre-registered core runs, in order, relaunchable, and never started past a stop time."""

import importlib.util
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
S = 27_500


@pytest.fixture
def grid(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("core_grid_under_test", ROOT / "scripts" / "core_grid.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(mod, "RETRY_WAIT_S", 0)
    yield mod
    for name in ("core_grid_under_test", "pilots", "pilot_report"):
        sys.modules.pop(name, None)


class Clock:
    def __init__(self, start: datetime):
        self.t = start

    def __call__(self) -> datetime:
        return self.t


def finish(grid, exp: str, primary=0.9) -> None:
    run = grid.RUNS / exp
    run.mkdir(parents=True, exist_ok=True)
    (run / "final.pt").write_bytes(b"")
    (run / "eval.json").write_text(json.dumps({"primary_endpoint": primary, "splits": {}}), encoding="utf-8")


def fake_trainer(grid, clock=None, minutes=30, fail: dict | None = None):
    """Stands in for pilots.sh: records each exp_id, advances the clock, and 'finishes' the run unless told to fail."""
    calls, fail = [], dict(fail or {})

    def sh(cmd):
        exp = cmd[cmd.index("--exp-id") + 1]
        calls.append(exp)
        if clock:
            clock.t += timedelta(minutes=minutes)
        if fail.get(exp, 0) > 0:
            fail[exp] -= 1
            raise subprocess.CalledProcessError(1, cmd)
        finish(grid, exp)
    return sh, calls


MINUTES = {arm: 30.0 for arm in ("bpe_num", "char", "dec_db", "dec_bd", "learned", "none", "gelu", "answer_first", "ref")}


def test_the_plan_is_the_36_pre_registered_runs_in_stage_order(grid):
    """RESEARCH_DESIGN.md §8: C-tok -> C-dec -> C-arch -> C-af -> C-data -> C-dtok, 3 seeds per arm."""
    import pilot_report
    runs = grid.plan(S)
    assert len(runs) == 36 and len({r.exp for r in runs}) == 36
    assert list(dict.fromkeys(r.stage for r in runs)) == ["C-tok", "C-dec", "C-arch", "C-af", "C-data", "C-dtok"]
    assert Counter((r.stage, r.arm) for r in runs) == Counter(
        {(stage, arm): n for stage, arms in pilot_report.GRID for arm, n in arms})
    assert {r.seed for r in runs} == {0, 1, 2} and {r.steps for r in runs} == {S}
    assert sorted({r.n for r in runs if r.stage == "C-data"}) == [2_000, 8_000, 32_000]
    assert {(r.arm, r.n) for r in runs if r.stage == "C-dtok"} == {("bpe_num", 8_000)}
    assert {r.n for r in runs if r.stage not in ("C-data", "C-dtok")} == {128_000}


def test_the_central_contrast_comes_first_with_all_its_seeds(grid):
    """If the night is cut short, T-bpe-num (C1, C2) is complete over its three paired seeds before anything else."""
    assert [r.exp for r in grid.plan(S)[:3]] == [f"bpe_num-s{s}-n128000-st{S}" for s in range(3)]


def test_run_names_follow_train_py_and_pair_with_refs_p4_runs(grid):
    import pilots
    assert grid.Run("C-x", "ref", 1, 128_000, S).exp == pilots.p4_exp(1, S)
    assert grid.Run("C-data", "ref", 2, 2_000, S).exp == f"ref-s2-n2000-st{S}"


def test_each_run_trains_at_S_with_its_arm_config_and_is_evaluated(grid):
    cmd = grid.command(grid.Run("C-dtok", "bpe_num", 1, 8_000, S))
    assert cmd[1:] == ["-B", "scripts/train.py", "--config", "configs/arms/bpe_num.yaml", "--seed", "1",
                       "--steps", str(S), "--n-train", "8000", "--exp-id", f"bpe_num-s1-n8000-st{S}", "--then-eval"]
    assert "--lr" not in cmd   # the LR chosen by P3 is in the arm config; --lr would also rename the run


def test_finished_runs_are_skipped_and_the_rest_run_in_order(grid, monkeypatch):
    runs = grid.plan(S)[:4]
    finish(grid, runs[0].exp)
    sh, calls = fake_trainer(grid)
    monkeypatch.setattr(grid.pilots, "sh", sh)
    assert grid.run_grid(runs, MINUTES, stop_by=None) == []
    assert calls == [r.exp for r in runs[1:]]


def test_a_half_written_eval_json_is_not_a_finished_run(grid):
    run = grid.RUNS / "x"
    run.mkdir(parents=True)
    (run / "final.pt").write_bytes(b"")
    (run / "eval.json").write_text('{"primary_endpoint": 0.9', encoding="utf-8")
    assert not grid.done(run)
    (run / "eval.json").write_text(json.dumps({"primary_endpoint": 0.9}), encoding="utf-8")
    assert grid.done(run)
    (run / "final.pt").unlink()
    assert not grid.done(run)


def test_a_failed_run_is_retried_from_its_checkpoint(grid, monkeypatch):
    runs = grid.plan(S)[:2]
    sh, calls = fake_trainer(grid, fail={runs[0].exp: 2})
    monkeypatch.setattr(grid.pilots, "sh", sh)
    assert grid.run_grid(runs, MINUTES, stop_by=None) == []
    assert calls == [runs[0].exp] * 3 + [runs[1].exp]


def test_a_run_that_keeps_failing_stops_the_grid_instead_of_skipping_ahead(grid, monkeypatch):
    """Skipping would break the pre-registered order and hide a systematic failure behind 35 more crashes."""
    runs = grid.plan(S)[:2]
    sh, calls = fake_trainer(grid, fail={runs[0].exp: 99})
    monkeypatch.setattr(grid.pilots, "sh", sh)
    with pytest.raises(subprocess.CalledProcessError):
        grid.run_grid(runs, MINUTES, stop_by=None)
    assert calls == [runs[0].exp] * grid.TRIES


def test_a_run_that_exits_cleanly_but_is_not_finished_stops_the_grid(grid, monkeypatch):
    runs = grid.plan(S)[:2]
    monkeypatch.setattr(grid.pilots, "sh", lambda cmd: None)
    with pytest.raises(RuntimeError, match=runs[0].exp):
        grid.run_grid(runs, MINUTES, stop_by=None)


def test_no_run_starts_that_is_projected_to_end_after_stop_by(grid, monkeypatch):
    """30-min runs with a 10% margin (33 min) from 05:00 against 07:00: three fit, the fourth would end at 07:03."""
    clock = Clock(datetime(2026, 10, 20, 5, 0))
    sh, calls = fake_trainer(grid, clock=clock, minutes=30)
    monkeypatch.setattr(grid.pilots, "sh", sh)
    runs = grid.plan(S)[:6]
    left = grid.run_grid(runs, MINUTES, stop_by=datetime(2026, 10, 20, 7, 0), now=clock)
    assert calls == [r.exp for r in runs[:3]]
    assert left == runs[3:]


def test_a_failed_run_refused_a_retry_by_stop_by_is_reported_as_a_failure(grid, monkeypatch):
    """Code review: otherwise the log ends like a scheduled stop and a crashing run goes unnoticed till morning."""
    clock = Clock(datetime(2026, 10, 20, 6, 0))
    runs = grid.plan(S)[:1]
    sh, calls = fake_trainer(grid, clock=clock, minutes=30, fail={runs[0].exp: 1})
    monkeypatch.setattr(grid.pilots, "sh", sh)
    with pytest.raises(RuntimeError, match="failed"):
        grid.run_grid(runs, MINUTES, stop_by=datetime(2026, 10, 20, 7, 0), now=clock)
    assert calls == [runs[0].exp]   # 06:30 + 33 min > 07:00: the retry is not started either


def test_the_dry_run_applies_the_margin_and_marks_where_stop_by_cuts(grid):
    """Code review: the dry run must predict what run_grid will do. 33-min slots from 05:00 against 07:00 fit three."""
    runs = grid.plan(S)[:5]
    finish(grid, runs[0].exp)
    lines = grid.dry_run(runs, MINUTES, stop_by=datetime(2026, 10, 20, 7, 0), now=datetime(2026, 10, 20, 5, 0))
    assert lines[0].endswith("done")
    assert [l.split("ends ~")[-1] for l in lines[1:4]] == ["Tue 05:33", "Tue 06:06", "Tue 06:39"]
    assert lines[4].startswith("----- stop-by") and runs[4].exp in lines[5] and "ends" not in lines[5]


def test_inputs_name_a_missing_pilot_artifact(grid, monkeypatch):
    monkeypatch.setattr(grid.pilot_report, "load", lambda name: None if name == "p4_seed_variance.json" else {})
    with pytest.raises(SystemExit, match="p4_seed_variance.json"):
        grid.inputs()


def test_inputs_refuse_an_S_that_differs_between_p2_and_p4(grid, monkeypatch):
    """The grid trains at P2's S; the costs and REF's paired runs come from P4's. They must be the same S."""
    monkeypatch.setattr(grid.pilot_report, "load", lambda name: {})
    monkeypatch.setattr(grid.pilot_report, "projection", lambda *a: {"S": 25_000, "minutes": {"ref": (20.0, 1.0)}})
    monkeypatch.setattr(grid.pilots, "budget", lambda: S)
    with pytest.raises(SystemExit, match="25000"):
        grid.inputs()
    monkeypatch.setattr(grid.pilot_report, "projection", lambda *a: {"S": S, "minutes": {"ref": (20.0, 1.0)}})
    assert grid.inputs() == (S, {"ref": 21.0})


@pytest.mark.parametrize("now, expected", [
    (datetime(2026, 10, 19, 22, 30), datetime(2026, 10, 20, 7, 0)),
    (datetime(2026, 10, 20, 5, 0), datetime(2026, 10, 20, 7, 0)),
    (datetime(2026, 10, 20, 7, 0), datetime(2026, 10, 21, 7, 0)),
])
def test_stop_by_is_the_next_occurrence_of_that_time(grid, now, expected):
    assert grid.next_time("07:00", now) == expected

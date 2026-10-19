"""mathgen.stats.contrasts: C1-C12 (RESEARCH_DESIGN.md §6) built from the runs' per-item eval records."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from mathgen.stats import contrasts as C
from mathgen.stats.inference import estimate, per_seed

S = 1_000


def rec(key, correct, template="arith_integer", family="F-int", set_="G", n_comp_steps=1, div_in=True, div_out=True):
    return {"key": key, "correct": bool(correct), "template": template, "family": family, "set": set_,
            "n_comp_steps": n_comp_steps, "div_in": div_in, "div_out": div_out}


def write(runs: Path, arm: str, seed: int, split: str, records: list[dict], n: int = C.N_FULL,
          finished: bool = True) -> None:
    d = runs / C.exp_id(arm, seed, n, S) / "eval"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    if finished:
        (d.parent / "eval.json").write_text("{}", encoding="utf-8")


def mixed(correct_int: list[int], correct_mat: list[int]) -> list[dict]:
    return ([rec(f"i{j}", c) for j, c in enumerate(correct_int)]
            + [rec(f"m{j}", c, template="mat_add", family="F-mat") for j, c in enumerate(correct_mat)])


def test_a_paired_contrast_pairs_items_by_key_not_by_file_order(tmp_path):
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1, 1, 0], [1]))
        write(tmp_path, "bpe_num", s, "test_id_unseen", list(reversed(mixed([1, 0, 0], [0]))))
    c1 = C.build("C1", C.Records(tmp_path), S)
    assert [sorted(v.tolist()) for v in c1[0].per_seed] == [[0.0, 0.0, 1.0]] * 3     # F-int only: i1 differs
    assert estimate(c1) == pytest.approx(1 / 3)
    c2 = C.build("C2", C.Records(tmp_path), S)
    assert estimate(c2) == pytest.approx(1.0)                                 # F-mat: m0 1 vs 0


def test_item_sets_that_differ_between_arms_are_refused(tmp_path):
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1, 1], []))
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed([1], []))
    with pytest.raises(ValueError, match="item sets differ"):
        C.build("C1", C.Records(tmp_path), S)


def test_c3_is_b_in_d_out_minus_d_in_b_out(tmp_path):
    for s in range(3):
        write(tmp_path, "dec_bd", s, "test_id_unseen", mixed([1, 1], [1]))
        write(tmp_path, "dec_db", s, "test_id_unseen", mixed([0, 1], [1]))
    assert estimate(C.build("C3", C.Records(tmp_path), S)) == pytest.approx(1 / 3)


def test_c7_is_none_minus_rope_on_every_ood_longer_item(tmp_path):
    for s in range(3):
        write(tmp_path, "none", s, "ood_longer", [rec("a", 1), rec("b", 1, set_="M", template="deriv_power")])
        write(tmp_path, "ref", s, "ood_longer", [rec("a", 0), rec("b", 0, set_="M", template="deriv_power")])
    assert estimate(C.build("C7", C.Records(tmp_path), S)) == pytest.approx(1.0)   # M-set items count too


def test_c10_is_the_seen_unseen_gap_at_2k_minus_the_gap_at_128k(tmp_path):
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1, 0], []), n=2_000)          # 0.5
        write(tmp_path, "ref", s, "train_recall", mixed([1, 1, 1, 1], []), n=2_000)      # 1.0 -> gap 0.5
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1, 1], []))                   # 1.0
        write(tmp_path, "ref", s, "train_recall",                                        # G-set 1.0 -> gap 0
              mixed([1], []) + [rec("x", 0, set_="M", template="deriv_power")])
    c10 = C.build("C10", C.Records(tmp_path), S)
    assert per_seed(c10) == pytest.approx([0.5] * 3)


def test_c11_is_a_difference_in_differences_on_shared_items(tmp_path):
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1, 1], []), n=8_000)
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed([0, 0], []), n=8_000)     # 8K: +1.0
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1, 1], []))
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed([1, 0], []))             # 128K: +0.5
    assert estimate(C.build("C11", C.Records(tmp_path), S)) == pytest.approx(0.5)


def test_c12_matches_block_and_test_by_template_over_refs_five_seeds(tmp_path):
    """Each block template weighs the same: (0.0 - 1.0) for arith_integer and (1.0 - 0.5) for mat_det -> -0.25.
    Pooled it would be 2/3 - 3/4, and vec_dot's test item (no block) would enter."""
    block = [rec("b1", 0), rec("b2", 1, template="mat_det", family="F-mat"),
             rec("b3", 1, template="mat_det", family="F-mat")]
    test = [rec("t1", 1), rec("t2", 1, template="mat_det", family="F-mat"),
            rec("t3", 0, template="mat_det", family="F-mat"), rec("t4", 1, template="vec_dot", family="F-mat")]
    for s in range(5):
        write(tmp_path, "ref", s, "block", block)
        write(tmp_path, "ref", s, "test_id_unseen", test)
    c12 = C.build("C12", C.Records(tmp_path), S)
    assert len(c12) == 4 and all(len(g.per_seed) == 5 for g in c12)   # 2 templates x (block, test); 5 seeds
    assert estimate(c12) == pytest.approx(-0.25)
    assert estimate(C.build_exploratory("E-C12-pooled", C.Records(tmp_path), S)) == pytest.approx(2 / 3 - 3 / 4)


def test_a_contrast_with_missing_runs_is_pending_and_names_them(tmp_path):
    for s in range(2):
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1], []))
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed([1], []))
    write(tmp_path, "ref", 2, "test_id_unseen", mixed([1], []))
    with pytest.raises(C.Pending) as e:
        C.build("C1", C.Records(tmp_path), S)
    assert e.value.missing == [C.exp_id("bpe_num", 2, C.N_FULL, S)]


def test_a_run_still_being_evaluated_is_pending(tmp_path):
    """eval_run writes each split's records as it goes and eval.json last; a half-evaluated run must not count."""
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1], []))
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed([1], []), finished=(s != 1))
    with pytest.raises(C.Pending) as e:
        C.build("C1", C.Records(tmp_path), S)
    assert e.value.missing == [C.exp_id("bpe_num", 1, C.N_FULL, S)]


def test_every_pre_registered_contrast_is_specified_once():
    assert [s.id for s in C.SPECS] == [f"C{i}" for i in range(1, 13)]
    assert [s.id for s in C.SPECS if s.holm] == [f"C{i}" for i in range(1, 12)]          # §7.3: Holm over C1-C11
    assert {s.id for s in C.SPECS if s.equivalence} == {"C2", "C4", "C8", "C12"}
    assert {s.id for s in C.SPECS if s.test == "cmh"} == {f"C{i}" for i in range(1, 10)}


def test_the_negative_control_keeps_only_items_whose_numbers_tokenize_identically(tmp_path):
    """§6: C1/C2's delta is expected to be ~0 on items where T-digit and T-bpe-num split nothing differently."""
    same = [rec("a", 1, div_in=False, div_out=False), rec("b", 1, div_in=True, div_out=False)]
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", same)
        write(tmp_path, "bpe_num", s, "test_id_unseen", [rec("a", 0, div_in=False, div_out=False),
                                                         rec("b", 0, div_in=True, div_out=False)])
    seeds = C.build_exploratory("E-negctl", C.Records(tmp_path), S)
    assert [v.tolist() for v in seeds[0].per_seed] == [[1.0]] * 3


def test_c9_is_split_by_the_number_of_computational_hint_steps(tmp_path):
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", [rec("a", 1, n_comp_steps=1), rec("b", 1, n_comp_steps=3)])
        write(tmp_path, "answer_first", s, "test_id_unseen", [rec("a", 1, n_comp_steps=1),
                                                              rec("b", 0, n_comp_steps=3)])
    assert estimate(C.build_exploratory("E-C9-steps>=2", C.Records(tmp_path), S)) == 1.0
    assert estimate(C.build_exploratory("E-C9-steps<2", C.Records(tmp_path), S)) == 0.0


def test_exploratory_results_carry_estimates_but_no_verdict(tmp_path):
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1, 1], [1]))
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed([0, 1], [1]))
    out = C.analyze(tmp_path, S, sesoi=0.02, n_boot=200)["exploratory"]
    assert out["E-C2-F-mat"]["delta"] == 0 and "verdict" not in out["E-C2-F-mat"]
    assert out["E-C2-F-frac"]["status"] == "error" and "no items" in out["E-C2-F-frac"]["error"]   # none in this data


def test_analyze_applies_the_decision_rule_and_holm_over_the_whole_family(tmp_path):
    """Only C1's runs exist: C1 is tested against a Holm family of 11, the rest are pending."""
    rng = np.random.default_rng(0)
    for s in range(3):
        a = (rng.random(400) < 0.95).astype(int).tolist()
        b = (rng.random(400) < 0.60).astype(int).tolist()
        same = (rng.random(400) < 0.9).astype(int).tolist()
        write(tmp_path, "ref", s, "test_id_unseen", mixed(a, same))
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed(b, same))
    out = C.analyze(tmp_path, S, sesoi=0.02, n_boot=500)
    c1, c2 = out["contrasts"]["C1"], out["contrasts"]["C2"]
    assert c1["status"] == "done" and c1["verdict"] == "effect" and c1["as_predicted"] is True
    assert c1["p_holm"] == pytest.approx(min(1.0, 11 * c1["p"]))
    assert c2["delta"] == 0 and c2["verdict"] == "equivalent" and c2["as_predicted"] is None   # identical outputs
    assert out["contrasts"]["C4"]["status"] == "pending" and out["complete"] is False


def test_a_run_being_re_evaluated_is_pending(tmp_path):
    """Code review: a re-evaluation rewrites the split files while the old eval.json is still there."""
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", mixed([1], []))
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed([1], []))
    run = tmp_path / C.exp_id("bpe_num", 2, C.N_FULL, S)
    later = (run / "eval.json").stat().st_mtime + 10
    os.utime(run / "eval" / "test_id_unseen.jsonl", (later, later))
    with pytest.raises(C.Pending):
        C.build("C1", C.Records(tmp_path), S)
    (run / "eval" / "test_id_unseen.jsonl").write_text('{"key": "i0", "corr', encoding="utf-8")   # mid-write
    os.utime(run / "eval.json", (later + 10, later + 10))
    with pytest.raises(C.Pending):
        C.build("C1", C.Records(tmp_path), S)


def _two_arms(tmp_path, a_int, b_int, a_mat, b_mat):
    for s in range(3):
        write(tmp_path, "ref", s, "test_id_unseen", mixed(a_int, a_mat))
        write(tmp_path, "bpe_num", s, "test_id_unseen", mixed(b_int, b_mat))


def test_a_significant_c2_effect_below_zero_is_flagged_opposite_to_prediction(tmp_path):
    """Code review: a negative C2 contradicts both H1b (> 0) and H1b' (within +-SESOI)."""
    _two_arms(tmp_path, [1] * 50, [1] * 50, [0] * 300 + [1] * 100, [1] * 400)
    c2 = C.analyze(tmp_path, S, sesoi=0.02, n_boot=300)["contrasts"]["C2"]
    assert c2["verdict"] == "effect" and c2["delta"] < 0 and c2["as_predicted"] is False
    assert 0 < c2["p_tost"] <= 1 and "ci90_nested" in c2 and "verdict_with_bootstrap_p" in c2


def test_c12_can_conclude_a_difference_with_its_own_p(tmp_path):
    """Code review: C12 is outside the Holm family but has its own bootstrap test (§7.2), so a decisive gap is an
    effect (supporting H4a'), not 'inconclusive'."""
    block = [rec(f"b{i}", 0) for i in range(100)]
    test = [rec(f"t{i}", 1) for i in range(100)]
    for s in range(5):
        write(tmp_path, "ref", s, "block", block)
        write(tmp_path, "ref", s, "test_id_unseen", test)
    c12 = C.analyze(tmp_path, S, sesoi=0.02, n_boot=300)["contrasts"]["C12"]
    assert c12["delta"] == -1.0 and c12["p"] == pytest.approx(2 / 301) and c12["verdict"] == "effect"
    assert "p_holm" not in c12 and c12["as_predicted"] is None


def test_learned_minus_rope_on_ood_is_reported_as_exploratory(tmp_path):
    """Code review: §6 lists 'learned - rope on OOD' among the exploratory analyses."""
    for s in range(3):
        for arm, c in (("learned", 1), ("ref", 0)):
            write(tmp_path, arm, s, "ood_longer", [rec("x", c)])
            write(tmp_path, arm, s, "ood_same", [rec("y", 1 - c)])
    assert estimate(C.build_exploratory("E-learned-rope-ood_longer", C.Records(tmp_path), S)) == 1.0
    assert estimate(C.build_exploratory("E-learned-rope-ood_same", C.Records(tmp_path), S)) == -1.0

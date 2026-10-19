"""mathgen.stats.inference: the pre-registered estimate, CI, tests and decision rule (RESEARCH_DESIGN.md §7)."""

import math

import numpy as np
import pytest

from mathgen.stats.inference import (cmh_paired_p, estimate, hier_bootstrap, holm, interval, bootstrap_p,
                                     per_seed, verdict)


def test_the_estimate_is_the_mean_over_seeds_of_the_summed_group_means():
    seeds = [[np.array([1.0, 0.0]), np.array([0.5])],    # seed 0: 0.5 + 0.5 = 1.0
             [np.array([0.0, 0.0, 0.3])]]                 # seed 1: 0.1
    assert per_seed(seeds) == pytest.approx([1.0, 0.1])
    assert estimate(seeds) == pytest.approx(0.55)


def test_the_bootstrap_is_reproducible_and_centred_on_the_estimate():
    rng = np.random.default_rng(1)
    seeds = [[rng.choice([-1.0, 0.0, 1.0], size=500, p=[0.1, 0.7, 0.2])] for _ in range(3)]
    a, b = hier_bootstrap(seeds, n_boot=2_000, seed=7), hier_bootstrap(seeds, n_boot=2_000, seed=7)
    assert np.array_equal(a, b)
    assert a.mean() == pytest.approx(estimate(seeds), abs=0.01)


def test_a_constant_difference_has_a_zero_width_interval():
    seeds = [[np.full(50, 0.25)] for _ in range(3)]
    assert interval(hier_bootstrap(seeds, n_boot=500, seed=0), 0.95) == pytest.approx((0.25, 0.25))


def test_resampling_seeds_widens_the_interval_when_seeds_disagree():
    """Same items, but one seed shifted: item-only resampling would ignore the between-seed spread."""
    base = np.random.default_rng(2).choice([0.0, 1.0], size=2_000)
    agree = [[base - 0.5] for _ in range(3)]
    disagree = [[base - 0.5], [base - 0.5], [base - 0.3]]
    width = lambda s: np.subtract(*interval(hier_bootstrap(s, n_boot=2_000, seed=0), 0.95)[::-1])
    assert width(disagree) > 2 * width(agree)


def test_a_known_effect_is_covered_and_zero_is_excluded():
    rng = np.random.default_rng(3)
    seeds = [[(rng.random(3_000) < 0.9).astype(float) - (rng.random(3_000) < 0.8).astype(float)] for _ in range(3)]
    lo, hi = interval(hier_bootstrap(seeds, n_boot=4_000, seed=0), 0.95)
    assert lo < 0.10 < hi and lo > 0


def test_bootstrap_p_is_two_sided():
    assert bootstrap_p(np.array([0.1, 0.2, 0.3, -0.1])) == pytest.approx(0.5)     # 2 * 1/4
    assert bootstrap_p(np.array([0.1, 0.2])) == pytest.approx(0.0)
    assert bootstrap_p(np.array([0.0, 0.0])) == pytest.approx(1.0)


def test_cmh_pools_discordant_pairs_over_seeds():
    """Seed 0: 20 A-only, 5 B-only; seed 1: 10 and 5. chi2 = (30 - 10)^2 / 40 = 10, 1 df."""
    seeds = [np.array([1] * 20 + [-1] * 5 + [0] * 100), np.array([1] * 10 + [-1] * 5 + [0] * 50)]
    assert cmh_paired_p(seeds) == pytest.approx(math.erfc(math.sqrt(10 / 2)))
    assert cmh_paired_p([np.zeros(10)]) == 1.0


def test_holm_keeps_the_full_family_size_when_some_p_values_are_pending():
    # m = 4: sorted 0.005, 0.01, 0.03, 0.04 -> 0.02, 0.03, 0.06, 0.06 (monotone)
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    # a pending test counts as p = 1, so the others are still multiplied as in the full family
    assert holm([0.01, None, None, None]) == pytest.approx([0.04, None, None, None])


SESOI = 0.02


@pytest.mark.parametrize("kw, expected", [
    (dict(delta=0.05, seeds=[0.04, 0.06, 0.05], p_holm=0.001, ci90=(0.03, 0.07)), "effect"),
    (dict(delta=0.05, seeds=[0.04, -0.01, 0.05], p_holm=0.001, ci90=(0.03, 0.07)), "inconclusive"),   # sign
    (dict(delta=0.05, seeds=[0.04, 0.06, 0.05], p_holm=0.06, ci90=(0.03, 0.07)), "inconclusive"),     # p
    (dict(delta=0.015, seeds=[0.01, 0.02, 0.015], p_holm=0.001, ci90=(0.01, 0.019)), "inconclusive"),  # SESOI
    (dict(delta=0.005, seeds=[0.0, 0.01, 0.005], p_holm=0.4, ci90=(-0.01, 0.015), equivalence=True), "equivalent"),
    (dict(delta=0.005, seeds=[0.0, 0.01, 0.005], p_holm=0.4, ci90=(-0.01, 0.015)), "inconclusive"),   # no TOST part
    (dict(delta=0.005, seeds=[0.0, 0.01, 0.005], p_holm=0.4, ci90=(-0.01, 0.025), equivalence=True), "inconclusive"),
    (dict(delta=-0.3, seeds=[-0.3, -0.3, -0.3], p_holm=None, ci90=(-0.35, -0.25), equivalence=True), "inconclusive"),
])
def test_the_decision_rule(kw, expected):
    """§7.5: an effect needs the same sign in every seed, Holm p < .05 and |delta| > SESOI; equivalence needs the
    90% CI inside +-SESOI, and only for contrasts with an equivalence part. C12 has no Holm test (p_holm None)."""
    assert verdict(sesoi=SESOI, **kw) == expected

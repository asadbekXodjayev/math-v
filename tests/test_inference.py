"""mathgen.stats.inference: the pre-registered estimate, CI, tests and decision rule (RESEARCH_DESIGN.md §7)."""

import math

import numpy as np
import pytest

from mathgen.stats.inference import (Group, bootstrap_p, cmh_paired_p, estimate, hier_bootstrap, holm, interval,
                                     per_seed, tost_p, verdict)


def test_the_estimate_is_the_mean_over_seeds_of_the_summed_group_means():
    groups = [Group([np.array([1.0, 0.0]), np.array([0.0, 0.0])]),          # seed means 0.5, 0.0
              Group([np.array([0.5]), np.array([0.1, 0.1])], crossed=False)]  # seed means 0.5, 0.1
    assert per_seed(groups) == pytest.approx([1.0, 0.1])
    assert estimate(groups) == pytest.approx(0.55)


def test_a_crossed_group_needs_the_same_items_in_every_seed():
    with pytest.raises(ValueError, match="same items"):
        hier_bootstrap([Group([np.zeros(3), np.zeros(4)])], n_boot=10)


@pytest.mark.parametrize("crossed", [True, False])
def test_the_bootstrap_is_reproducible_and_centred_on_the_estimate(crossed):
    rng = np.random.default_rng(1)
    groups = [Group([rng.choice([-1.0, 0.0, 1.0], size=500, p=[0.1, 0.7, 0.2]) for _ in range(3)])]
    a = hier_bootstrap(groups, n_boot=2_000, seed=7, crossed=crossed)
    assert np.array_equal(a, hier_bootstrap(groups, n_boot=2_000, seed=7, crossed=crossed))
    assert a.mean() == pytest.approx(estimate(groups), abs=0.01)


def test_a_constant_difference_has_a_zero_width_interval():
    groups = [Group([np.full(50, 0.25)] * 3)]
    assert interval(hier_bootstrap(groups, n_boot=500, seed=0), 0.95) == pytest.approx((0.25, 0.25))


def test_resampling_seeds_widens_the_interval_when_seeds_disagree():
    base = np.random.default_rng(2).choice([0.0, 1.0], size=2_000)
    width = lambda g: np.subtract(*interval(hier_bootstrap(g, n_boot=2_000, seed=0), 0.95)[::-1])
    assert width([Group([base - 0.5, base - 0.5, base - 0.3])]) > 2 * width([Group([base - 0.5] * 3)])


def test_items_shared_by_all_seeds_are_resampled_once_per_draw():
    """Code review: eval items are crossed with seeds. An item effect repeated in every seed must count once, not
    k times; resampling items independently per seed (the nested reading) understates its variance ~k-fold."""
    v = np.random.default_rng(4).choice([-1.0, 0.0, 1.0], size=1_000)
    groups = [Group([v, v, v])]                          # identical per-item outcomes in all three seeds
    sd = lambda crossed: hier_bootstrap(groups, n_boot=4_000, seed=0, crossed=crossed).std()
    assert sd(True) == pytest.approx(v.std() / math.sqrt(len(v)), rel=0.08)   # as if one seed: no shrinkage
    assert sd(False) == pytest.approx(sd(True) / math.sqrt(3), rel=0.12)        # nested: too narrow


def test_run_specific_items_are_resampled_independently_per_seed():
    """A run's own train-recall sample is not shared, so its groups stay independent even in crossed mode."""
    rng = np.random.default_rng(5)
    vs = [rng.choice([0.0, 1.0], size=800) for _ in range(3)]
    a = hier_bootstrap([Group(vs, crossed=False)], n_boot=3_000, seed=1, crossed=True)
    b = hier_bootstrap([Group(vs, crossed=False)], n_boot=3_000, seed=1, crossed=False)
    assert np.array_equal(a, b)


def test_a_known_effect_is_covered_and_zero_is_excluded():
    rng = np.random.default_rng(3)
    a, b = (rng.random(3_000) < 0.9).astype(float), (rng.random(3_000) < 0.8).astype(float)
    groups = [Group([a - b + rng.normal(0, 0.01, 3_000) for _ in range(3)], crossed=True)]
    lo, hi = interval(hier_bootstrap(groups, n_boot=4_000, seed=0), 0.95)
    assert lo < 0.10 < hi and lo > 0


def test_bootstrap_p_is_two_sided_and_never_zero():
    """Code review: a bootstrap p cannot be 0; it is bounded by (count + 1) / (B + 1)."""
    assert bootstrap_p(np.array([0.1, 0.2, 0.3, -0.1])) == pytest.approx(2 * 2 / 5)
    assert bootstrap_p(np.array([0.1, 0.2, 0.3])) == pytest.approx(2 * 1 / 4)
    assert bootstrap_p(np.array([0.0, 0.0])) == pytest.approx(1.0)


def test_tost_p_is_the_larger_of_the_two_one_sided_bootstrap_p_values():
    boot = np.array([-0.01, 0.0, 0.01, 0.03])      # one draw at or beyond +0.02, none at or below -0.02
    assert tost_p(boot, sesoi=0.02) == pytest.approx((1 + 1) / 5)


def test_cmh_pools_discordant_pairs_over_seeds():
    """Seed 0: 20 A-only, 5 B-only; seed 1: 10 and 5. chi2 = (30 - 10)^2 / 40 = 10, 1 df."""
    seeds = [np.array([1] * 20 + [-1] * 5 + [0] * 100), np.array([1] * 10 + [-1] * 5 + [0] * 50)]
    assert cmh_paired_p(seeds) == pytest.approx(math.erfc(math.sqrt(10 / 2)))
    assert cmh_paired_p([np.zeros(10)]) == 1.0


def test_holm_keeps_the_full_family_size_when_some_p_values_are_pending():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.01, None, None, None]) == pytest.approx([0.04, None, None, None])


def test_a_pending_test_can_only_lower_the_others_adjusted_p_when_it_arrives():
    """Code review: Holm-adjusted p is non-decreasing in every raw p, and a pending p can only fall from 1."""
    assert holm([0.03, None])[0] == pytest.approx(0.06)
    assert holm([0.03, 0.01])[0] == pytest.approx(0.03)


SESOI = 0.02


@pytest.mark.parametrize("kw, expected", [
    (dict(delta=0.05, seeds=[0.04, 0.06, 0.05], p_adj=0.001, ci90=(0.03, 0.07)), "effect"),
    (dict(delta=0.05, seeds=[0.04, -0.01, 0.05], p_adj=0.001, ci90=(0.03, 0.07)), "inconclusive"),   # sign
    (dict(delta=0.05, seeds=[0.04, 0.06, 0.05], p_adj=0.06, ci90=(0.03, 0.07)), "inconclusive"),     # p
    (dict(delta=0.015, seeds=[0.01, 0.02, 0.015], p_adj=0.001, ci90=(0.01, 0.019)), "inconclusive"),  # SESOI
    (dict(delta=0.005, seeds=[0.0, 0.01, 0.005], p_adj=0.4, ci90=(-0.01, 0.015), equivalence=True), "equivalent"),
    (dict(delta=0.005, seeds=[0.0, 0.01, 0.005], p_adj=0.4, ci90=(-0.01, 0.015)), "inconclusive"),   # no TOST part
    (dict(delta=0.005, seeds=[0.0, 0.01, 0.005], p_adj=0.4, ci90=(-0.01, 0.025), equivalence=True), "inconclusive"),
    (dict(delta=-0.3, seeds=[-0.3, -0.3, -0.3], p_adj=None, ci90=(-0.35, -0.25), equivalence=True), "inconclusive"),
])
def test_the_decision_rule(kw, expected):
    """§7.5: an effect needs the same sign in every seed, p < .05 (Holm-adjusted within C1-C11) and
    |delta| > SESOI; equivalence needs the 90% CI inside +-SESOI, only where an equivalence part is registered."""
    assert verdict(sesoi=SESOI, **kw) == expected

"""
The pre-registered estimate, interval, tests and decision rule (RESEARCH_DESIGN.md §7).

A contrast is given per seed as a list of item groups, each a vector of per-item values. Groups are resampled
independently; within a group, items are resampled jointly, so a paired difference stays paired. The seed's value
is the sum of its group means, and the contrast is the mean over seeds:

    paired A - B on shared items     one group: correct_A - correct_B per item
    a gap between two item sets      two groups: +correct on one set, -correct on the other

Hierarchical bootstrap: resample seeds with replacement, then items within each drawn seed (independently for
every draw, so a seed drawn twice gets two item resamples).
"""

import math

import numpy as np

N_BOOT = 10_000
ALPHA = 0.05
_CELLS = 2_000_000   # resample in chunks of about this many draws (~16 MB), whatever the group size

SeedGroups = list[np.ndarray]


def per_seed(seeds: list[SeedGroups]) -> list[float]:
    return [float(sum(g.mean() for g in groups)) for groups in seeds]


def estimate(seeds: list[SeedGroups]) -> float:
    return float(np.mean(per_seed(seeds)))


def _resampled_means(v: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    if len(v) == 0:
        raise ValueError("empty item group")
    out, chunk = np.empty(draws), max(1, _CELLS // len(v))
    for i in range(0, draws, chunk):
        m = min(chunk, draws - i)
        out[i:i + m] = v[rng.integers(0, len(v), size=(m, len(v)))].mean(axis=1)
    return out


def hier_bootstrap(seeds: list[SeedGroups], n_boot: int = N_BOOT, seed: int = 0) -> np.ndarray:
    """n_boot resampled values of the contrast."""
    rng, k = np.random.default_rng(seed), len(seeds)
    pick = rng.integers(0, k, size=(n_boot, k))   # the seed drawn into each of the k slots
    total = np.zeros(n_boot)
    for s, groups in enumerate(seeds):
        mask = pick == s
        slot = np.zeros((n_boot, k))
        slot[mask] = sum(_resampled_means(g, int(mask.sum()), rng) for g in groups)
        total += slot.sum(axis=1)
    return total / k


def interval(boot: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval."""
    lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def bootstrap_p(boot: np.ndarray) -> float:
    """Two-sided p from the bootstrap distribution (§7.2, for C10-C12)."""
    return float(min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))))


def cmh_paired_p(seeds: list[np.ndarray]) -> float:
    """Seed-stratified Cochran-Mantel-Haenszel test on paired binary outcomes (§7.2, for C1-C9). Each vector
    holds correct_A - correct_B per item. With every pair as its own stratum, CMH is McNemar on the discordant
    pairs pooled over seeds: chi2 = (b - c)^2 / (b + c), 1 df, no continuity correction."""
    b = sum(int((v == 1).sum()) for v in seeds)
    c = sum(int((v == -1).sum()) for v in seeds)
    if b + c == 0:
        return 1.0
    return math.erfc(math.sqrt((b - c) ** 2 / (b + c) / 2))


def holm(p: list[float | None]) -> list[float | None]:
    """Holm-adjusted p over the whole pre-registered family. A pending test (None) counts as p = 1, so the
    family size never shrinks while results are incomplete (conservative); it stays None in the output."""
    m = len(p)
    order = sorted(range(m), key=lambda i: 1.0 if p[i] is None else p[i])
    adj, running = [None] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * (1.0 if p[i] is None else p[i])))
        adj[i] = None if p[i] is None else running
    return adj


def verdict(delta: float, seeds: list[float], p_holm: float | None, ci90: tuple[float, float], sesoi: float,
            equivalence: bool = False) -> str:
    """§7.5. 'effect' needs (a) the same sign in every paired seed, (b) Holm p < .05, (c) |delta| > SESOI.
    'equivalent' needs the 90% CI inside +-SESOI, for contrasts pre-registered with an equivalence part.
    Anything else is 'inconclusive'."""
    same_sign = all(math.copysign(1, s) == math.copysign(1, delta) and s != 0 for s in seeds)
    if p_holm is not None and same_sign and p_holm < ALPHA and abs(delta) > sesoi:
        return "effect"
    if equivalence and -sesoi < ci90[0] and ci90[1] < sesoi:
        return "equivalent"
    return "inconclusive"

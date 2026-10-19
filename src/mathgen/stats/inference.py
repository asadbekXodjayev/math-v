"""
The pre-registered estimate, interval, tests and decision rule (RESEARCH_DESIGN.md §7).

A contrast is a list of item groups. A group holds one vector of per-item values per seed; the seed's value is
the sum of its group means, and the contrast is the mean over seeds:

    paired A - B on shared items     one group: correct_A - correct_B per item
    a gap between two item sets      two groups: +correct on one set, -correct on the other

Hierarchical bootstrap: each draw resamples the seeds with replacement and then the items. The eval items are
the same in every seed (crossed with seeds, not nested in them), so a *crossed* group draws one item resample
per bootstrap draw and applies it to every seed; otherwise an item's effect, repeated in every seed, would count
as k independent draws (decisions.md DV-004). A group whose items differ by run (a run's own train-recall
sample) is resampled independently for every drawn seed. `crossed=False` resamples every group that way: the
nested reading of §7.1, reported as a sensitivity analysis.
"""

import math
from dataclasses import dataclass

import numpy as np

N_BOOT = 10_000
ALPHA = 0.05
_CELLS = 2_000_000   # resample in chunks of about this many draws (~16 MB), whatever the group size


@dataclass(frozen=True)
class Group:
    per_seed: list[np.ndarray]
    crossed: bool = True   # the same items, in the same order, in every seed


def per_seed(groups: list[Group]) -> list[float]:
    k = len(groups[0].per_seed)
    return [float(sum(g.per_seed[s].mean() for g in groups)) for s in range(k)]


def estimate(groups: list[Group]) -> float:
    return float(np.mean(per_seed(groups)))


def _resampled_means(v: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    if len(v) == 0:
        raise ValueError("empty item group")
    out, chunk = np.empty(draws), max(1, _CELLS // len(v))
    for i in range(0, draws, chunk):
        m = min(chunk, draws - i)
        out[i:i + m] = v[rng.integers(0, len(v), size=(m, len(v)))].mean(axis=1)
    return out


def _crossed_means(M: np.ndarray, draws: int, rng: np.random.Generator) -> np.ndarray:
    """(k, draws): every seed's mean under the same item resample per draw."""
    k, n = M.shape
    out, chunk = np.empty((k, draws)), max(1, _CELLS // (k * n))
    for i in range(0, draws, chunk):
        m = min(chunk, draws - i)
        out[:, i:i + m] = M[:, rng.integers(0, n, size=(m, n))].mean(axis=2)
    return out


def hier_bootstrap(groups: list[Group], n_boot: int = N_BOOT, seed: int = 0, crossed: bool = True) -> np.ndarray:
    """n_boot resampled values of the contrast."""
    rng, k = np.random.default_rng(seed), len(groups[0].per_seed)
    pick = rng.integers(0, k, size=(n_boot, k))   # the seed drawn into each of the k slots
    total = np.zeros(n_boot)
    for g in groups:
        if crossed and g.crossed:
            if len({len(v) for v in g.per_seed}) != 1:
                raise ValueError("a crossed group needs the same items in every seed")
            means = _crossed_means(np.stack(g.per_seed), n_boot, rng)
            total += means[pick, np.arange(n_boot)[:, None]].sum(axis=1)
            continue
        for s, v in enumerate(g.per_seed):
            mask = pick == s
            slot = np.zeros((n_boot, k))
            slot[mask] = _resampled_means(v, int(mask.sum()), rng)
            total += slot.sum(axis=1)
    return total / k


def interval(boot: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval."""
    lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def _tail(count: int, n: int) -> float:
    return (count + 1) / (n + 1)   # a bootstrap tail probability is never 0


def bootstrap_p(boot: np.ndarray) -> float:
    """Two-sided p from the bootstrap distribution (§7.2, for C10-C12)."""
    return float(min(1.0, 2 * min(_tail(int((boot <= 0).sum()), len(boot)), _tail(int((boot >= 0).sum()), len(boot)))))


def tost_p(boot: np.ndarray, sesoi: float) -> float:
    """TOST from the bootstrap distribution: the larger of the one-sided p for delta >= +SESOI and <= -SESOI.
    Below .05 exactly when the 90% percentile interval lies inside +-SESOI (up to the +1 bound)."""
    return float(max(_tail(int((boot >= sesoi).sum()), len(boot)), _tail(int((boot <= -sesoi).sum()), len(boot))))


def cmh_paired_p(seeds: list[np.ndarray]) -> float:
    """Seed-stratified Cochran-Mantel-Haenszel test on paired binary outcomes (§7.2, for C1-C9). Each vector
    holds correct_A - correct_B per item. With every pair as its own stratum, CMH is McNemar on the discordant
    pairs pooled over seeds: chi2 = (b - c)^2 / (b + c), 1 df, no continuity correction. It treats the same item
    in different seeds as independent pairs, so the crossed-bootstrap p is reported beside it (DV-004)."""
    b = sum(int((v == 1).sum()) for v in seeds)
    c = sum(int((v == -1).sum()) for v in seeds)
    if b + c == 0:
        return 1.0
    return math.erfc(math.sqrt((b - c) ** 2 / (b + c) / 2))


def holm(p: list[float | None]) -> list[float | None]:
    """Holm-adjusted p over the whole pre-registered family. A pending test (None) counts as p = 1, so the
    family size never shrinks while results are incomplete. Adjusted p is non-decreasing in every raw p, so the
    values while tests are pending are upper bounds: they can only fall as the remaining tests arrive."""
    m = len(p)
    order = sorted(range(m), key=lambda i: 1.0 if p[i] is None else p[i])
    adj, running = [None] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * (1.0 if p[i] is None else p[i])))
        adj[i] = None if p[i] is None else running
    return adj


def verdict(delta: float, seeds: list[float], p_adj: float | None, ci90: tuple[float, float], sesoi: float,
            equivalence: bool = False) -> str:
    """§7.5. 'effect' needs (a) the same sign in every paired seed, (b) p < .05 (Holm-adjusted for C1-C11),
    (c) |delta| > SESOI. 'equivalent' needs the 90% CI inside +-SESOI, for contrasts pre-registered with an
    equivalence part. Anything else is 'inconclusive'."""
    same_sign = all(math.copysign(1, s) == math.copysign(1, delta) and s != 0 for s in seeds)
    if p_adj is not None and same_sign and p_adj < ALPHA and abs(delta) > sesoi:
        return "effect"
    if equivalence and -sesoi < ci90[0] and ci90[1] < sesoi:
        return "equivalent"
    return "inconclusive"

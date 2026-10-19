"""
The confirmatory contrasts C1-C12 (RESEARCH_DESIGN.md §6) as item groups (see inference.py), built from the
per-item eval records in runs/<exp_id>/eval/<split>.jsonl, and the analysis that applies §7 to them.

Pairing: C1-C9 and C11 compare runs on the same items, matched by instance key (the same data, order and
initialization seed across arms, and the same eval items in every seed). REF's runs at N = 128K are pilot P4's.
A run counts once its eval finished: eval.json exists and no split file is newer than it (a re-evaluation
rewrites the split files first). Operational choices that §6/§7 leave open are logged in decisions.md (I-012,
DV-004).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from mathgen.stats.inference import (N_BOOT, Group, bootstrap_p, cmh_paired_p, estimate, hier_bootstrap, holm,
                                     interval, per_seed, tost_p, verdict)

N_FULL = 128_000
CORE_SEEDS = (0, 1, 2)
REF_SEEDS = (0, 1, 2, 3, 4)
FIELDS = ("key", "correct", "template", "family", "set", "n_comp_steps", "div_in", "div_out")


def exp_id(arm: str, seed: int, n: int, S: int) -> str:
    return f"{arm}-s{seed}-n{n}-st{S}"


class Pending(Exception):
    def __init__(self, missing: list[str]):
        self.missing = missing
        super().__init__(f"missing runs: {', '.join(missing)}")


class Records:
    """Per-item eval records of finished evals, read once per (run, split)."""

    def __init__(self, runs: Path):
        self.runs, self._cache = Path(runs), {}

    def get(self, exp: str, split: str) -> list[dict] | None:
        if (exp, split) not in self._cache:
            self._cache[exp, split] = self._read(self.runs / exp, split)
        return self._cache[exp, split]

    @staticmethod
    def _read(run: Path, split: str) -> list[dict] | None:
        done, path = run / "eval.json", run / "eval" / f"{split}.jsonl"
        if not (done.exists() and path.exists()) or path.stat().st_mtime > done.stat().st_mtime:
            return None
        try:
            return [{f: r[f] for f in FIELDS} for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())]
        except json.JSONDecodeError:   # being rewritten right now
            return None

    def need(self, wanted: list[tuple[str, str]]) -> dict[tuple[str, str], list[dict]]:
        got = {w: self.get(*w) for w in wanted}
        missing = sorted({exp for (exp, _), v in got.items() if v is None})
        if missing:
            raise Pending(missing)
        return got


Keep = Callable[[dict], bool]
G: Keep = lambda r: r["set"] == "G"
ALL: Keep = lambda r: True


def family(*names: str) -> Keep:
    return lambda r: r["set"] == "G" and r["family"] in names


def _keyed(records: list[dict], keep: Keep) -> dict[str, int]:
    out = {}
    for r in records:
        if keep(r):
            if r["key"] in out:
                raise ValueError(f"duplicate item key {r['key']}")
            out[r["key"]] = int(r["correct"])
    return out


def _same_items(named: dict[str, dict[str, int]]) -> list[str]:
    keysets = {name: set(d) for name, d in named.items()}
    first = next(iter(keysets.values()))
    if any(k != first for k in keysets.values()):
        raise ValueError(f"item sets differ between {', '.join(keysets)}")
    if not first:
        raise ValueError(f"no items to compare in {', '.join(keysets)}")
    return sorted(first)


def paired(a: str, b: str, split: str, keep: Keep, n: int = N_FULL):
    """A - B on the same items, per core seed: one crossed group."""
    def build(rec: Records, S: int) -> list[Group]:
        names = {(arm, s): exp_id(arm, s, n, S) for s in CORE_SEEDS for arm in (a, b)}
        data = rec.need([(e, split) for e in names.values()])
        d = {names[arm, s]: _keyed(data[names[arm, s], split], keep) for arm in (a, b) for s in CORE_SEEDS}
        keys = _same_items(d)   # across arms and seeds
        return [Group([np.array([d[names[a, s]][k] - d[names[b, s]][k] for k in keys], dtype=float)
                       for s in CORE_SEEDS])]
    return build


def _c10(rec: Records, S: int) -> list[Group]:
    """REF, G-set: (train-recall - test-ID-unseen) at N = 2K minus the same gap at N = 128K. The test items are
    shared (one crossed group); each run's train-recall items are its own sample (independent groups)."""
    names = {(s, n): exp_id("ref", s, n, S) for s in CORE_SEEDS for n in (2_000, N_FULL)}
    data = rec.need([(e, sp) for e in names.values() for sp in ("test_id_unseen", "train_recall")])
    t = {names[s, n]: _keyed(data[names[s, n], "test_id_unseen"], G) for s in CORE_SEEDS for n in (2_000, N_FULL)}
    keys = _same_items(t)
    recall = lambda s, n: np.array([int(r["correct"]) for r in data[names[s, n], "train_recall"] if G(r)], dtype=float)
    return [Group([-np.array([t[names[s, 2_000]][k] - t[names[s, N_FULL]][k] for k in keys], dtype=float)
                   for s in CORE_SEEDS]),
            Group([recall(s, 2_000) for s in CORE_SEEDS], crossed=False),
            Group([-recall(s, N_FULL) for s in CORE_SEEDS], crossed=False)]


def _c11(rec: Records, S: int) -> list[Group]:
    """(T-digit - T-bpe-num) at N = 8K minus the same at N = 128K, primary endpoint, on shared items."""
    names = {(arm, s, n): exp_id(arm, s, n, S) for arm in ("ref", "bpe_num") for s in CORE_SEEDS
             for n in (8_000, N_FULL)}
    data = rec.need([(e, "test_id_unseen") for e in names.values()])
    d = {e: _keyed(data[e, "test_id_unseen"], G) for e in names.values()}
    keys = _same_items(d)
    c = lambda arm, s, n, k: d[names[arm, s, n]][k]
    return [Group([np.array([(c("ref", s, 8_000, k) - c("bpe_num", s, 8_000, k))
                             - (c("ref", s, N_FULL, k) - c("bpe_num", s, N_FULL, k)) for k in keys], dtype=float)
                   for s in CORE_SEEDS])]


def _ref_block_and_test(rec: Records, S: int) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]], dict]:
    names = {s: exp_id("ref", s, N_FULL, S) for s in REF_SEEDS}
    data = rec.need([(e, sp) for e in names.values() for sp in ("block", "test_id_unseen")])
    block = {e: _keyed(data[e, "block"], ALL) for e in names.values()}
    test = {e: _keyed(data[e, "test_id_unseen"], G) for e in names.values()}
    _same_items(block), _same_items(test)
    template = {r["key"]: r["template"] for e in names.values() for sp in ("block", "test_id_unseen")
                for r in data[e, sp]}
    return block, test, template


def _c12(rec: Records, S: int) -> list[Group]:
    """REF block - REF test-ID-unseen, matched by template: the mean over block templates of (block accuracy -
    that template's test-ID-unseen accuracy), over REF's five seeds. Per template, two crossed groups scaled 1/T."""
    block, test, template = _ref_block_and_test(rec, S)
    runs = list(block)
    templates = sorted({template[k] for k in block[runs[0]]})
    groups = []
    for t in templates:
        bk = sorted(k for k in block[runs[0]] if template[k] == t)
        tk = sorted(k for k in test[runs[0]] if template[k] == t)
        if not tk:
            raise ValueError(f"block template {t} has no test-ID-unseen items")
        groups += [Group([np.array([block[e][k] for k in bk], dtype=float) / len(templates) for e in runs]),
                   Group([-np.array([test[e][k] for k in tk], dtype=float) / len(templates) for e in runs])]
    return groups


def _c12_pooled(rec: Records, S: int) -> list[Group]:
    """C12 without template matching (exploratory): all block items vs all G-set test-ID-unseen items."""
    block, test, _ = _ref_block_and_test(rec, S)
    runs = list(block)
    bk, tk = sorted(block[runs[0]]), sorted(test[runs[0]])
    return [Group([np.array([block[e][k] for k in bk], dtype=float) for e in runs]),
            Group([-np.array([test[e][k] for k in tk], dtype=float) for e in runs])]


@dataclass(frozen=True)
class Spec:
    id: str
    hypothesis: str
    contrast: str
    endpoint: str
    prediction: str
    direction: int | None  # +1: a significant effect below 0 is opposite to prediction; None: two-sided
    test: str              # "cmh" (paired item outcomes) or "bootstrap" (differences of gaps)
    equivalence: bool      # has a pre-registered TOST part
    holm: bool             # in the Holm family (C1-C11)
    build: Callable[[Records, int], list[Group]]


PRIMARY = "test-ID-unseen, G-set (primary)"
SPECS = [
    Spec("C1", "H1a", "T-digit - T-bpe-num", "test-ID-unseen, F-int G-set", "> 0", 1, "cmh", False, True,
         paired("ref", "bpe_num", "test_id_unseen", family("F-int"))),
    Spec("C2", "H1b vs H1b'", "T-digit - T-bpe-num", "test-ID-unseen, F-frac + F-mat + F-calc G-set",
         "> 0 (H1b) or within ±SESOI (H1b')", 1, "cmh", True, True,
         paired("ref", "bpe_num", "test_id_unseen", family("F-frac", "F-mat", "F-calc"))),
    Spec("C3", "H1c vs H1c'", "B-in/D-out - D-in/B-out", PRIMARY, "> 0", 1, "cmh", False, True,
         paired("dec_bd", "dec_db", "test_id_unseen", G)),
    Spec("C4", "H2", "T-digit - T-char", PRIMARY, "two-sided; equivalence possible", None, "cmh", True, True,
         paired("ref", "char", "test_id_unseen", G)),
    Spec("C5", "H6-pe (ID)", "rope - learned", PRIMARY, ">= 0", 1, "cmh", False, True,
         paired("ref", "learned", "test_id_unseen", G)),
    Spec("C6", "H6-pe (ID)", "rope - none", PRIMARY, ">= 0", 1, "cmh", False, True,
         paired("ref", "none", "test_id_unseen", G)),
    Spec("C7", "H6-pe (length OOD)", "none - rope", "OOD-longer, all items", ">= 0", 1, "cmh", False, True,
         paired("none", "ref", "ood_longer", ALL)),
    Spec("C8", "H6-ffn vs H6-ffn'", "swiglu - gelu", PRIMARY, "two-sided; equivalence possible", None, "cmh", True,
         True, paired("ref", "gelu", "test_id_unseen", G)),
    Spec("C9", "C-AF", "hints-first - answer-first", PRIMARY, "> 0", 1, "cmh", False, True,
         paired("ref", "answer_first", "test_id_unseen", G)),
    Spec("C10", "H3 vs H3'", "(train-recall - test-ID-unseen) at N=2K minus at N=128K, REF", "G-set", "> 0", 1,
         "bootstrap", False, True, _c10),
    Spec("C11", "H5-tok vs H5-tok'", "(T-digit - T-bpe-num) at N=8K minus at N=128K", PRIMARY, "two-sided", None,
         "bootstrap", False, True, _c11),
    Spec("C12", "H4a vs H4a'", "REF block - REF test-ID-unseen, matched by template", "block vs test-ID-unseen",
         "within ±SESOI (H4a); an effect supports H4a'", None, "bootstrap", True, False, _c12),
]
BY_ID = {s.id: s for s in SPECS}

# §6 "descriptive / exploratory": estimates and CIs only; no verdict, not in the Holm family.
NO_DIVERGENCE: Keep = lambda r: r["set"] == "G" and not r["div_in"] and not r["div_out"]
EXPLORATORY = {
    **{f"E-C2-{f}": ("C2 per family: T-digit - T-bpe-num, " + f + " G-set",
                     paired("ref", "bpe_num", "test_id_unseen", family(f))) for f in ("F-frac", "F-mat", "F-calc")},
    "E-negctl": ("negative control for C1/C2: T-digit - T-bpe-num on items whose prompt and target numbers "
                 "tokenize identically (expected ~0)", paired("ref", "bpe_num", "test_id_unseen", NO_DIVERGENCE)),
    "E-C9-steps>=2": ("C9 on templates with >= 2 computational hint steps",
                      paired("ref", "answer_first", "test_id_unseen", lambda r: G(r) and r["n_comp_steps"] >= 2)),
    "E-C9-steps<2": ("C9 on templates with < 2 computational hint steps",
                     paired("ref", "answer_first", "test_id_unseen", lambda r: G(r) and r["n_comp_steps"] < 2)),
    **{f"E-learned-rope-{sp}": (f"learned - rope on {sp}, all items", paired("learned", "ref", sp, ALL))
       for sp in ("ood_same", "ood_longer")},
    "E-C12-pooled": ("C12 pooled, not matched by template: REF block - REF test-ID-unseen (all G-set items)",
                     _c12_pooled),
}


def build(contrast_id: str, rec: Records, S: int) -> list[Group]:
    return BY_ID[contrast_id].build(rec, S)


def build_exploratory(name: str, rec: Records, S: int) -> list[Group]:
    return EXPLORATORY[name][1](rec, S)


def _summary(groups: list[Group], n_boot: int, boot_seed: int) -> tuple[dict, np.ndarray]:
    boot = hier_bootstrap(groups, n_boot, seed=boot_seed)
    return {"status": "done", "delta": estimate(groups), "per_seed": per_seed(groups), "ci95": interval(boot, 0.95),
            "ci90": interval(boot, 0.90), "n_items": [sum(len(g.per_seed[s]) for g in groups)
                                                      for s in range(len(groups[0].per_seed))]}, boot


def analyze(runs: Path, S: int, sesoi: float, n_boot: int = N_BOOT, rec: Records | None = None) -> dict:
    """Every contrast whose runs exist, with the §7 decision rule (Holm over the full C1-C11 family), plus two
    sensitivity verdicts: the crossed-bootstrap p in place of CMH, and the nested-bootstrap CI (DV-004)."""
    rec, out = rec or Records(runs), {}
    for i, spec in enumerate(SPECS):
        meta = {"hypothesis": spec.hypothesis, "contrast": spec.contrast, "endpoint": spec.endpoint,
                "prediction": spec.prediction, "test": spec.test}
        try:
            groups = spec.build(rec, S)
        except Pending as e:
            out[spec.id] = meta | {"status": "pending", "missing": e.missing}
            continue
        summary, boot = _summary(groups, n_boot, boot_seed=i)
        nested = hier_bootstrap(groups, n_boot, seed=i, crossed=False)
        p_boot = bootstrap_p(boot)
        p = cmh_paired_p([v for v in groups[0].per_seed]) if spec.test == "cmh" else p_boot
        out[spec.id] = meta | summary | {"p": p, "p_boot": p_boot, "ci90_nested": interval(nested, 0.90),
                                         "ci95_nested": interval(nested, 0.95)}
        if spec.equivalence:
            out[spec.id]["p_tost"] = tost_p(boot, sesoi)
    family_ids = [s.id for s in SPECS if s.holm]
    for key in ("p", "p_boot"):
        for cid, adj in zip(family_ids, holm([out[c].get(key) for c in family_ids])):
            out[cid][f"{key}_holm"] = adj
    for spec in SPECS:
        r = out[spec.id]
        if r["status"] != "done":
            continue
        # C12 has its own test (§7.2) but is outside the Holm family (§7.3): its criterion (b) uses its own p.
        p_adj, p_boot_adj = (r["p_holm"], r["p_boot_holm"]) if spec.holm else (r["p"], r["p_boot"])
        rule = lambda p, ci: verdict(r["delta"], r["per_seed"], p, ci, sesoi, spec.equivalence)
        r["verdict"] = rule(p_adj, r["ci90"])
        r["verdict_with_bootstrap_p"] = rule(p_boot_adj, r["ci90"])
        r["verdict_with_nested_ci"] = rule(p_adj, r["ci90_nested"])
        r["as_predicted"] = (r["delta"] > 0) if r["verdict"] == "effect" and spec.direction == 1 else None
    exploratory = {}
    for j, (name, (label, builder)) in enumerate(EXPLORATORY.items()):
        try:
            exploratory[name] = {"label": label} | _summary(builder(rec, S), n_boot, boot_seed=100 + j)[0]
        except Pending as e:
            exploratory[name] = {"label": label, "status": "pending", "missing": e.missing}
        except ValueError as e:   # e.g. no item in a cell; descriptive, so recorded rather than fatal
            exploratory[name] = {"label": label, "status": "error", "error": str(e)}
    return {"S": S, "sesoi": sesoi, "n_boot": n_boot, "complete": all(r["status"] == "done" for r in out.values()),
            "contrasts": out, "exploratory": exploratory}

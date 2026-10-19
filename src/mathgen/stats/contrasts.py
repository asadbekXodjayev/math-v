"""
The confirmatory contrasts C1-C12 (RESEARCH_DESIGN.md §6) as per-seed item groups (see inference.py), built
from the per-item eval records in runs/<exp_id>/eval/<split>.jsonl, and the analysis that applies §7 to them.

Pairing: C1-C9 and C11 compare runs on the same items, matched by instance key within a seed (the same data,
order and initialization seed across arms). REF's runs at N = 128K are pilot P4's. A run counts only once its
eval.json exists, i.e. its eval finished. Operational choices that §6 leaves open are logged in decisions.md
(I-012): C7 uses every OOD-longer item (G- and M-set), as P4's OOD-longer SD did; C12 matches block and
test-ID-unseen items by template, each block template weighing the same, over REF's five seeds.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from mathgen.stats.inference import (N_BOOT, bootstrap_p, cmh_paired_p, estimate, hier_bootstrap, holm, interval,
                                     per_seed, verdict)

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
    """Per-item eval records, read once per (run, split)."""

    def __init__(self, runs: Path):
        self.runs, self._cache = Path(runs), {}

    def get(self, exp: str, split: str) -> list[dict] | None:
        if (exp, split) not in self._cache:
            run = self.runs / exp
            path = run / "eval" / f"{split}.jsonl"
            ok = (run / "eval.json").exists() and path.exists()   # eval.json is written last: the eval finished
            self._cache[exp, split] = ([{f: r[f] for f in FIELDS} for r in map(json.loads, path.read_text(
                encoding="utf-8").splitlines())] if ok else None)
        return self._cache[exp, split]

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
    """A - B on the same items, per core seed."""
    def build(rec: Records, S: int) -> list[list[np.ndarray]]:
        names = {(arm, s): exp_id(arm, s, n, S) for s in CORE_SEEDS for arm in (a, b)}
        data = rec.need([(e, split) for e in names.values()])
        out = []
        for s in CORE_SEEDS:
            A, B = (_keyed(data[names[arm, s], split], keep) for arm in (a, b))
            keys = _same_items({names[a, s]: A, names[b, s]: B})
            out.append([np.array([A[k] - B[k] for k in keys], dtype=float)])
        return out
    return build


def _c10(rec: Records, S: int) -> list[list[np.ndarray]]:
    """REF, G-set: (train-recall - test-ID-unseen) at N = 2K minus the same gap at N = 128K. Test items are
    shared (paired); each run's train-recall items are its own sample, so they form separate groups."""
    names = {(s, n): exp_id("ref", s, n, S) for s in CORE_SEEDS for n in (2_000, N_FULL)}
    data = rec.need([(e, sp) for e in names.values() for sp in ("test_id_unseen", "train_recall")])
    out = []
    for s in CORE_SEEDS:
        t2, t128 = (_keyed(data[names[s, n], "test_id_unseen"], G) for n in (2_000, N_FULL))
        keys = _same_items({names[s, 2_000]: t2, names[s, N_FULL]: t128})
        r2, r128 = ([int(r["correct"]) for r in data[names[s, n], "train_recall"] if G(r)] for n in (2_000, N_FULL))
        out.append([-np.array([t2[k] - t128[k] for k in keys], dtype=float),
                    np.array(r2, dtype=float), -np.array(r128, dtype=float)])
    return out


def _c11(rec: Records, S: int) -> list[list[np.ndarray]]:
    """(T-digit - T-bpe-num) at N = 8K minus the same at N = 128K, primary endpoint, on shared items."""
    names = {(arm, s, n): exp_id(arm, s, n, S) for arm in ("ref", "bpe_num") for s in CORE_SEEDS
             for n in (8_000, N_FULL)}
    data = rec.need([(e, "test_id_unseen") for e in names.values()])
    out = []
    for s in CORE_SEEDS:
        d = {names[a, s, n]: _keyed(data[names[a, s, n], "test_id_unseen"], G)
             for a in ("ref", "bpe_num") for n in (8_000, N_FULL)}
        keys = _same_items(d)
        r8, b8, r128, b128 = (d[names[a, s, n]] for a, n in (("ref", 8_000), ("bpe_num", 8_000),
                                                             ("ref", N_FULL), ("bpe_num", N_FULL)))
        out.append([np.array([(r8[k] - b8[k]) - (r128[k] - b128[k]) for k in keys], dtype=float)])
    return out


def _c12(rec: Records, S: int) -> list[list[np.ndarray]]:
    """REF block - REF test-ID-unseen, matched by template: the mean over block templates of (block accuracy -
    test-ID-unseen accuracy of that template). Block and test items differ, so every template contributes two
    independently resampled groups, scaled by 1/T."""
    names = {s: exp_id("ref", s, N_FULL, S) for s in REF_SEEDS}
    data = rec.need([(e, sp) for e in names.values() for sp in ("block", "test_id_unseen")])
    out = []
    for s in REF_SEEDS:
        block, test = data[names[s], "block"], [r for r in data[names[s], "test_id_unseen"] if G(r)]
        templates = sorted({r["template"] for r in block})
        groups = []
        for t in templates:
            b = [int(r["correct"]) for r in block if r["template"] == t]
            u = [int(r["correct"]) for r in test if r["template"] == t]
            if not u:
                raise ValueError(f"block template {t} has no test-ID-unseen items")
            groups += [np.array(b, dtype=float) / len(templates), -np.array(u, dtype=float) / len(templates)]
        out.append(groups)
    return out


def _c12_pooled(rec: Records, S: int) -> list[list[np.ndarray]]:
    """C12 without template matching (exploratory): all block items vs all G-set test-ID-unseen items."""
    names = {s: exp_id("ref", s, N_FULL, S) for s in REF_SEEDS}
    data = rec.need([(e, sp) for e in names.values() for sp in ("block", "test_id_unseen")])
    return [[np.array([int(r["correct"]) for r in data[names[s], "block"]], dtype=float),
             -np.array([int(r["correct"]) for r in data[names[s], "test_id_unseen"] if G(r)], dtype=float)]
            for s in REF_SEEDS]


@dataclass(frozen=True)
class Spec:
    id: str
    hypothesis: str
    contrast: str
    endpoint: str
    prediction: str        # "> 0", ">= 0" or "two-sided"
    test: str              # "cmh" (paired item outcomes) or "bootstrap" (differences of gaps)
    equivalence: bool      # has a pre-registered TOST part
    holm: bool             # in the Holm family (C1-C11)
    build: Callable[[Records, int], list[list[np.ndarray]]]


PRIMARY = "test-ID-unseen, G-set (primary)"
SPECS = [
    Spec("C1", "H1a", "T-digit - T-bpe-num", "test-ID-unseen, F-int G-set", "> 0", "cmh", False, True,
         paired("ref", "bpe_num", "test_id_unseen", family("F-int"))),
    Spec("C2", "H1b vs H1b'", "T-digit - T-bpe-num", "test-ID-unseen, F-frac + F-mat + F-calc G-set", "two-sided",
         "cmh", True, True, paired("ref", "bpe_num", "test_id_unseen", family("F-frac", "F-mat", "F-calc"))),
    Spec("C3", "H1c vs H1c'", "B-in/D-out - D-in/B-out", PRIMARY, "> 0", "cmh", False, True,
         paired("dec_bd", "dec_db", "test_id_unseen", G)),
    Spec("C4", "H2", "T-digit - T-char", PRIMARY, "two-sided", "cmh", True, True,
         paired("ref", "char", "test_id_unseen", G)),
    Spec("C5", "H6-pe (ID)", "rope - learned", PRIMARY, ">= 0", "cmh", False, True,
         paired("ref", "learned", "test_id_unseen", G)),
    Spec("C6", "H6-pe (ID)", "rope - none", PRIMARY, ">= 0", "cmh", False, True,
         paired("ref", "none", "test_id_unseen", G)),
    Spec("C7", "H6-pe (length OOD)", "none - rope", "OOD-longer, all items", ">= 0", "cmh", False, True,
         paired("none", "ref", "ood_longer", ALL)),
    Spec("C8", "H6-ffn vs H6-ffn'", "swiglu - gelu", PRIMARY, "two-sided", "cmh", True, True,
         paired("ref", "gelu", "test_id_unseen", G)),
    Spec("C9", "C-AF", "hints-first - answer-first", PRIMARY, "> 0", "cmh", False, True,
         paired("ref", "answer_first", "test_id_unseen", G)),
    Spec("C10", "H3 vs H3'", "(train-recall - test-ID-unseen) at N=2K minus at N=128K, REF", "G-set", "> 0",
         "bootstrap", False, True, _c10),
    Spec("C11", "H5-tok vs H5-tok'", "(T-digit - T-bpe-num) at N=8K minus at N=128K", PRIMARY, "two-sided",
         "bootstrap", False, True, _c11),
    Spec("C12", "H4a vs H4a'", "REF block - REF test-ID-unseen, matched by template", "block vs test-ID-unseen",
         "equivalence", "bootstrap", True, False, _c12),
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
    "E-C12-pooled": ("C12 pooled, not matched by template: REF block - REF test-ID-unseen (all G-set items)",
                     _c12_pooled),
}


def build(contrast_id: str, rec: Records, S: int) -> list[list[np.ndarray]]:
    return BY_ID[contrast_id].build(rec, S)


def build_exploratory(name: str, rec: Records, S: int) -> list[list[np.ndarray]]:
    return EXPLORATORY[name][1](rec, S)


def _summary(seeds: list[list[np.ndarray]], n_boot: int, boot_seed: int) -> tuple[dict, np.ndarray]:
    boot = hier_bootstrap(seeds, n_boot, seed=boot_seed)
    return {"status": "done", "delta": estimate(seeds), "per_seed": per_seed(seeds), "ci95": interval(boot, 0.95),
            "ci90": interval(boot, 0.90), "n_items": [sum(len(g) for g in groups) for groups in seeds]}, boot


def analyze(runs: Path, S: int, sesoi: float, n_boot: int = N_BOOT) -> dict:
    """Every contrast whose runs exist, with the §7 decision rule; Holm over the full C1-C11 family."""
    rec, out = Records(runs), {}
    for i, spec in enumerate(SPECS):
        meta = {"hypothesis": spec.hypothesis, "contrast": spec.contrast, "endpoint": spec.endpoint,
                "prediction": spec.prediction, "test": spec.test}
        try:
            seeds = spec.build(rec, S)
        except Pending as e:
            out[spec.id] = meta | {"status": "pending", "missing": e.missing}
            continue
        summary, boot = _summary(seeds, n_boot, boot_seed=i)
        p = cmh_paired_p([groups[0] for groups in seeds]) if spec.test == "cmh" else bootstrap_p(boot)
        out[spec.id] = meta | summary | {"p": p}
    family_ids = [s.id for s in SPECS if s.holm]
    for cid, adj in zip(family_ids, holm([out[c].get("p") for c in family_ids])):
        out[cid]["p_holm"] = adj
    for spec in SPECS:
        r = out[spec.id]
        if r["status"] != "done":
            continue
        r["verdict"] = verdict(r["delta"], r["per_seed"], r.get("p_holm"), r["ci90"], sesoi, spec.equivalence)
        r["as_predicted"] = (r["delta"] > 0 if spec.prediction in ("> 0", ">= 0") else None) \
            if r["verdict"] == "effect" else None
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

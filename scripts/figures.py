"""
M9 figures, generated from the analysis artifacts and the run directories; no number is typed in by hand.

    contrasts       C1-C11 and C12 (own scale): delta with 90% and 95% CIs, per-seed deltas, the ±SESOI band
    arms            primary endpoint per configuration: seed mean and every seed
    splits          accuracy per configuration on train-recall, test-ID-unseen, block, OOD-same and OOD-longer
    learning_curve  primary endpoint over N: T-digit (REF) and T-bpe-num
    error_mix       share of items per error category and configuration (test-ID-unseen, block, OOD-longer)
    loss_curves     training loss per arm (mean over seeds) against REF
    cost            training wall clock vs primary endpoint per configuration

Reads research/artifacts/contrasts.json, so run scripts/analyze.py first. Writes paper/figures/<name>.png and .svg.
Runs in its own venv (requirements-figures.txt), so the training venv's recorded pip freeze never changes.

Usage (from mathvis-model/):
    .venv-fig/Scripts/python.exe -B scripts/figures.py
"""

import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze  # noqa: E402
import error_analysis  # noqa: E402
from mathgen.stats.contrasts import N_FULL, exp_id  # noqa: E402

RUNS, ART, OUT = ROOT / "runs", ROOT / "research" / "artifacts", ROOT / "paper" / "figures"

# Palette: the dataviz reference instance, validated for the six error slots on white (2026-10-19).
SURFACE, INK, INK2, MUTED, GRID, AXIS, BAND = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#f0efec"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
REFERENCE = "#c3c2b7"   # REF drawn as the gray reference behind an emphasised arm
NAMES = {"ref": "T-digit (REF)", "bpe_num": "T-bpe-num", "char": "T-char", "dec_db": "D-in/B-out",
         "dec_bd": "B-in/D-out", "learned": "learned PE", "none": "no PE", "gelu": "GELU FFN",
         "answer_first": "answer-first"}


def label(arm: str, n: int) -> str:
    return NAMES[arm] + ("" if n == N_FULL else f", N = {n // 1000}K")


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.titlelocation": "left", "text.color": INK, "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "legend.frameon": False, "legend.fontsize": 8, "svg.fonttype": "none"})


def save(fig, name: str) -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / f"{name}.png", OUT / f"{name}.svg"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def pending_note(ax, text: str = "pending: no finished runs yet", corner: bool = False) -> None:
    x, y, ha = (0.97, 0.92, "right") if corner else (0.5, 0.5, "center")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va="center", color=MUTED)


# ---------------------------------------------------------------------------------------------- contrasts

SHORT = {"C1": "T-digit - T-bpe-num, F-int", "C2": "T-digit - T-bpe-num, F-frac/mat/calc", "C7": "none - rope, OOD-longer",
         "C10": "REF seen-unseen gap: N=2K minus 128K", "C11": "T-digit - T-bpe-num: N=8K minus 128K",
         "C12": "REF block - unseen, by template"}   # full wording: analysis_tables.md


def forest_rows(result: dict) -> list[dict]:
    """One row per contrast, in pre-registered order, values in percentage points."""
    rows = []
    for cid, r in result["contrasts"].items():
        row = {"id": cid, "text": f"{cid}  {SHORT.get(cid, r['contrast'])}", "done": r["status"] == "done"}
        if row["done"]:
            row |= {"delta": 100 * r["delta"], "seeds": [100 * s for s in r["per_seed"]],
                    "ci95": [100 * x for x in r["ci95"]], "ci90": [100 * x for x in r["ci90"]],
                    "verdict": r["verdict"] + {True: ", as predicted", False: ", opposite to prediction"}.get(
                        r.get("as_predicted"), "")}
            if cid == "C12" and r["verdict"] == "effect":   # C12's effect is the alternative to equivalence
                row["verdict"] = "effect: block differs from unseen (H4a')"
        rows.append(row)
    return rows


def _forest(ax, rows: list[dict], sesoi_pp: float) -> None:
    done = [r for r in rows if r["done"]]
    values = [x for r in done for x in r["ci95"] + r["seeds"]] + [-3 * sesoi_pp, 3 * sesoi_pp]
    lo, hi = min(values), max(values)   # always shows 0 and the band; not forced symmetric
    pad = 0.08 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.axvspan(-sesoi_pp, sesoi_pp, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax.set_yticks(range(len(rows)), [r["text"] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    for y, r in enumerate(rows):
        if not r["done"]:
            ax.text(0, y, "pending", ha="center", va="center", color=MUTED, fontsize=8)
            continue
        ax.plot(r["ci95"], [y, y], color=SERIES[0], lw=1.2, solid_capstyle="round", zorder=2)
        ax.plot(r["ci90"], [y, y], color=SERIES[0], lw=3.5, solid_capstyle="round", zorder=3)
        ax.scatter(r["seeds"], [y] * len(r["seeds"]), s=14, facecolor=SURFACE, edgecolor=INK2, lw=0.8, zorder=4)
        ax.scatter([r["delta"]], [y], s=42, color=SERIES[0], edgecolor=SURFACE, lw=1.5, zorder=5)
        ax.annotate(r["verdict"], (1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=8)


def fig_contrasts(result: dict) -> list[Path]:
    rows, sesoi = forest_rows(result), 100 * result["sesoi"]
    main, c12 = rows[:-1], rows[-1:]
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 5.8), height_ratios=[len(main), 1.6])
    _forest(axes[0], main, sesoi)
    _forest(axes[1], c12, sesoi)
    axes[0].set_title("Confirmatory contrasts C1–C11 (seeds 0–2)")
    axes[1].set_title("C12 on its own scale (REF, seeds 0–4)", fontsize=9)
    axes[1].set_xlabel("Δ (percentage points)")
    if not any(r["done"] for r in rows):
        pending_note(axes[0], "pending: no contrast has all its runs yet")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.01, 0.005, f"Filled dot: Δ (mean over paired seeds). Thick line: 90% CI; thin: 95% CI (crossed "
             f"hierarchical bootstrap). Open dots: per-seed Δ. Gray band: ±SESOI ({sesoi:.1f} pp).",
             color=INK2, fontsize=8)
    return save(fig, "contrasts")


# ---------------------------------------------------------------------------------------------- arms and splits

SPLITS = [("train_recall", "train-recall"), ("test_id_unseen", "test-ID-unseen"), ("block", "block"),
          ("ood_same", "OOD-same"), ("ood_longer", "OOD-longer")]


def config_evals(S: int) -> list[tuple[str, int, list[dict]]]:
    out = []
    for arm, n, seeds in analyze.CONFIGS:
        evs = [ev for s in seeds if (ev := analyze._eval(exp_id(arm, s, n, S)))]
        if evs:
            out.append((arm, n, evs))
    return out


def _dots(ax, ys, per_seed: list[list[float]], means: list[float]) -> None:
    for y, vals in zip(ys, per_seed):
        ax.scatter(vals, [y] * len(vals), s=12, facecolor=SURFACE, edgecolor=MUTED, lw=0.8, zorder=3)
    ax.scatter(means, ys, s=40, color=SERIES[0], edgecolor=SURFACE, lw=1.5, zorder=4)


def fig_arms(S: int) -> list[Path]:
    cfgs = config_evals(S)
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * max(len(cfgs), 3) + 1.0))
    if not cfgs:
        pending_note(ax)
        return save(fig, "arms")
    ys = range(len(cfgs))
    per_seed = [[100 * ev["primary_endpoint"] for ev in evs] for _, _, evs in cfgs]
    means = [statistics.fmean(v) for v in per_seed]
    _dots(ax, ys, per_seed, means)
    for y, m in zip(ys, means):
        ax.annotate(f"{m:.1f}%", (1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK2, fontsize=8)
    ax.set_yticks(list(ys), [f"{label(a, n)}  ({len(evs)} seeds)" for a, n, evs in cfgs])
    ax.set_ylim(len(cfgs) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("math-correct accuracy, test-ID-unseen G-set (primary endpoint, %)")
    ax.set_title("Primary endpoint per configuration (filled: seed mean; open: each seed)", fontsize=9)
    fig.tight_layout()
    return save(fig, "arms")


def fig_splits(S: int) -> list[Path]:
    cfgs = config_evals(S)
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(11, 0.32 * max(len(cfgs), 3) + 1.2), sharey=True)
    if not cfgs:
        pending_note(axes[len(SPLITS) // 2])
        return save(fig, "splits")
    ys = range(len(cfgs))
    for ax, (split, title) in zip(axes, SPLITS):
        per_seed = [[100 * ev["splits"][split]["acc"] for ev in evs] for _, _, evs in cfgs]
        _dots(ax, ys, per_seed, [statistics.fmean(v) for v in per_seed])
        ax.set_xlim(-4, 104)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(ys), [label(a, n) for a, n, _ in cfgs])
    axes[0].set_ylim(len(cfgs) - 0.5, -0.5)
    fig.supxlabel("math-correct accuracy (%), all items of the split; filled: seed mean, open: each seed",
                  color=INK2, fontsize=9)
    fig.tight_layout()
    return save(fig, "splits")


# ---------------------------------------------------------------------------------------------- learning curve

def curve_points(S: int, arm: str) -> list[tuple[int, list[float]]]:
    """(N, per-seed primary) for every N where all core seeds of the arm are finished."""
    out = []
    for n in analyze.CURVE_N:
        evs = [ev for s in (0, 1, 2) if (ev := analyze._eval(exp_id(arm, s, n, S)))]
        if len(evs) == 3:
            out.append((n, [100 * ev["primary_endpoint"] for ev in evs]))
    return out


def fig_learning_curve(S: int) -> list[Path]:
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    drawn = False
    for color, arm in ((SERIES[0], "ref"), (SERIES[1], "bpe_num")):
        pts = curve_points(S, arm)
        if not pts:
            continue
        drawn = True
        xs, means = [n for n, _ in pts], [statistics.fmean(v) for _, v in pts]
        ax.plot(xs, means, color=color, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label=NAMES[arm], zorder=3)
        for n, v in pts:
            ax.scatter([n] * len(v), v, s=12, facecolor=SURFACE, edgecolor=color, lw=0.8, zorder=2)
        ax.annotate(NAMES[arm], (xs[-1], means[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    color=INK2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(analyze.CURVE_N), [f"{n // 1000}K" for n in analyze.CURVE_N])
    ax.minorticks_off()
    ax.set_xlim(1_400, 200_000)
    ax.set_xlabel("distinct training examples N (log scale)")
    ax.set_ylabel("primary endpoint (%)")
    ax.set_title("Data efficiency (seeds 0–2; open dots are seeds)", fontsize=9)
    if drawn:
        ax.legend(loc="lower right")
    else:
        pending_note(ax)
    fig.tight_layout()
    return save(fig, "learning_curve")


# ---------------------------------------------------------------------------------------------- error mix

ERROR_SPLITS = [("test_id_unseen", "test-ID-unseen"), ("block", "block"), ("ood_longer", "OOD-longer")]
ERRORS = error_analysis.ERRORS[1:]   # every category except "correct", in a fixed order -> fixed slots


def fig_error_mix(S: int) -> list[Path]:
    per_split = {sp: error_analysis._finished(S, sp) for sp, _ in ERROR_SPLITS}
    cfgs = sorted({(a, n) for rows in per_split.values() for a, n, _, _ in rows},
                  key=[(a, n) for a, n, _ in analyze.CONFIGS].index)
    fig, axes = plt.subplots(1, len(ERROR_SPLITS), figsize=(11, 0.32 * max(len(cfgs), 3) + 1.4), sharey=True)
    if not cfgs:
        pending_note(axes[1])
        return save(fig, "error_mix")
    ys = {c: i for i, c in enumerate(cfgs)}
    for ax, (split, title) in zip(axes, ERROR_SPLITS):
        for arm, n, _, runs in per_split[split]:
            share, left = error_analysis.error_mix(runs)["share"], 0.0
            for color, e in zip(SERIES, ERRORS):
                w = 100 * share[e]
                if w > 0:
                    ax.barh(ys[arm, n], w, left=left, height=0.62, color=color, edgecolor=SURFACE, lw=1.0)
                left += w
        ax.set_xlim(0, 100)
        ax.set_title(f"{title}: share of items that are wrong (%)", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(list(ys.values()), [label(a, n) for a, n in cfgs])
    axes[0].set_ylim(len(cfgs) - 0.5, -0.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in SERIES]
    fig.legend(handles, [e.replace("_", " ") for e in ERRORS], loc="upper center", ncol=len(ERRORS),
               bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return save(fig, "error_mix")


# ---------------------------------------------------------------------------------------------- loss curves, cost

def mean_loss(S: int, arm: str, n: int, seeds) -> tuple[list[int], list[float]] | None:
    curves = []
    for s in seeds:
        path = RUNS / exp_id(arm, s, n, S) / "metrics.jsonl"
        if (RUNS / exp_id(arm, s, n, S) / "final.pt").exists() and path.exists():
            curves.append({m["step"]: m["train_loss"] for m in map(json.loads, path.read_text(encoding="utf-8")
                                                                   .splitlines()) if "train_loss" in m})
    if not curves:
        return None
    steps = sorted(set.intersection(*(set(c) for c in curves)))
    return steps, [statistics.fmean(c[t] for c in curves) for t in steps]


def fig_loss_curves(S: int) -> list[Path]:
    arms = [a for a, n, _ in analyze.CONFIGS if n == N_FULL and a != "ref"]
    cols = 4
    fig, axes = plt.subplots(math.ceil(len(arms) / cols), cols, figsize=(11, 4.6), sharex=True, sharey=True)
    ref = mean_loss(S, "ref", N_FULL, (0, 1, 2))
    for ax, arm in zip(axes.flat, arms):
        if ref:
            ax.plot(*ref, color=REFERENCE, lw=1.5, label="T-digit (REF)")
        cur = mean_loss(S, arm, N_FULL, (0, 1, 2))
        if cur:
            ax.plot(*cur, color=SERIES[0], lw=1.5, label=NAMES[arm])
        else:
            pending_note(ax, "pending", corner=True)
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:g}K"))
        ax.set_title(NAMES[arm], fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("step")
    fig.suptitle("Training loss (mean over finished seeds; gray: REF). Per-token loss is not comparable across "
                 "tokenizers.", x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    return save(fig, "loss_curves")


def fig_cost(S: int) -> list[Path]:
    pts = []
    for arm, n, seeds in analyze.CONFIGS:
        rows = [(json.loads((RUNS / e / "train_stats.json").read_text(encoding="utf-8"))["train_wall_s"] / 3600,
                 ev["primary_endpoint"]) for s in seeds if (ev := analyze._eval(e := exp_id(arm, s, n, S)))
                and (RUNS / e / "train_stats.json").exists()]
        if rows:
            pts.append((label(arm, n), statistics.fmean(h for h, _ in rows), 100 * statistics.fmean(p for _, p in rows)))
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    if not pts:
        pending_note(ax)
        return save(fig, "cost")
    ax.scatter([h for _, h, _ in pts], [p for _, _, p in pts], s=40, color=SERIES[0], edgecolor=SURFACE, lw=1.5,
               zorder=3)
    for name, h, p in pts:
        ax.annotate(name, (h, p), xytext=(6, 3), textcoords="offset points", color=INK2, fontsize=7.5)
    ax.set_xlabel("training wall clock per run (h, RTX 3050 Laptop, deterministic mode)")
    ax.set_ylabel("primary endpoint (%)")
    ax.set_title("Cost vs accuracy (seed means; same steps and batch for every arm)", fontsize=9)
    fig.tight_layout()
    return save(fig, "cost")


def main() -> list[Path]:
    style()
    S = json.loads((ART / "p2_budget.json").read_text(encoding="utf-8"))["S"]
    result = json.loads((ART / "contrasts.json").read_text(encoding="utf-8"))
    if result["S"] != S:
        raise SystemExit(f"contrasts.json is for S = {result['S']}, p2_budget.json says {S}: rerun scripts/analyze.py")
    paths = []
    for make in (lambda: fig_contrasts(result), fig_arms, fig_splits, fig_learning_curve, fig_error_mix,
                 fig_loss_curves, fig_cost):
        paths += make() if make.__name__ == "<lambda>" else make(S)
    print("wrote", ", ".join(p.name for p in paths))
    return paths


if __name__ == "__main__":
    main()

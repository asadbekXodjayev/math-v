# MathGen — Decisions and Deviation Log

Append-only. It records:
- every point where the frozen design (`RESEARCH_DESIGN.md`, tag `prereg-v1`) differs from the original 12-milestone plan;
- every later deviation from the frozen design.

Each entry gives the date, what changed, why, who decided, and the expected impact on claims.

---

## Part A — Design choices fixed at pre-registration (2026-10-17, before tag `prereg-v1`)

| ID | Change relative to the original plan | Reason | Decided by | Impact |
|---|---|---|---|---|
| D-001 | RQ reworded to RQ v2 (RQ-A/B/C + secondary) | M2: the integer-arithmetic tokenization effect is already established; the open part is transfer to structured families plus memorization accounting | user ("Adopt RQ v2 + all") | Framing only; same four research areas |
| D-002 | H1 split into H1a (integer replication), H1b (structured families), H1c (output vs input) | M2 §3.1; Baeumel et al. 2026 | user | More specific claims; H1a is labelled a replication |
| D-003 | New arms C-dec (D-in/B-out, B-in/D-out × 3 seeds) | Adopted proposal P-b; confound named by Baeumel et al. 2026 | user | +6 runs, ≈ +2.1 GPU-h |
| D-004 | H4 split into H4a (block holdout, equivalence) and H4b (larger operands, descriptive collapse) | M2 §3.2: the literature predicts opposite outcomes | user | H4b is no longer a confirmatory contrast |
| D-005 | H6 positional contrasts split by test type (C5/C6 in-distribution, C7 length OOD) | M2 §3.2/§3.6: RoPE best ID, NoPE best length OOD (Number Cookbook) | user | Directional predictions instead of two-sided |
| D-006 | New H5-tok (C11); T-bpe-num at N = 8K × 3 promoted from stretch item S1 into the core (arm C-dtok) | H5-tok was adopted and can't be tested without it | Claude, as a consequence of the adopted hypothesis; **flagged for G3** | +3 runs, ≈ +1.1 GPU-h; the user can cut it at G3 |
| D-007 | 23 templates, not 22 | M1 measured 23 generator functions | measurement | none |
| D-008 | Families defined (F-int / F-frac / F-mat / F-calc); G-set = 14 templates with space ≥ 500, M-set = 9 with ≤ 150 | Needed to operationalize H1a/H1b. The plan said G-set was "about ≥ 1K"; ≥ 500 keeps arith_pemdas, vec_angle, limit_substitution and deriv_polynomial in the hash-split endpoints | Claude | Smaller test pools for 512–1,250-instance templates (≈ 25% of the space) |
| D-009 | 7 block regions (B1–B7), not "about 6"; B5–B7 added so F-mat, F-frac and F-calc each have one | Each family has a block | Claude | +3 block regions in eval only |
| D-010 | Training sets vary with the run seed (seeds change data sampling as well as init and order); tokenizers fit on one fixed seed-0 sample | Captures data-sampling variance (Bouthillier et al. 2021) while pairing arms within a seed | Claude | Seed SD includes data variance, so it's a more conservative SESOI |
| D-011 | LR chosen by lowest val completion loss (not val accuracy) | Accuracy at 0.3·S is noisy; loss is comparable within an arm | Claude | none on claims |
| D-012 | Step-budget rule fixed (≥ 98% of best val accuracy, multiple of 2.5K, clamped to [10K, 30K]) | The plan said only "set in P2" | Claude | none on claims |
| D-013 | Context-length rule: smallest power of two ≥ the longest T-char sequence over all splits, ≥ 256 | Avoids the char-arm truncation found in audit F8 | Claude | Probably 512, measured in M4 |
| D-014 | Decision rule extended: hierarchical bootstrap CIs, TOST equivalence for nulls, SESOI = max(2 pp, 2 × REF seed SD) | M2 §3.9; the plan's rule could not support null claims | user (adopted P-i) | Null results can be reported as equivalence, not only "inconclusive" |
| D-015 | Core run count 52 → 61 (≈ 18 → ≈ 21 GPU-h) | D-003 + D-006 | user (D-003); flagged (D-006) | Shown again with measured costs at G3 |

---

## Part B — Deviations after `prereg-v1`

| ID | Date | Deviation | Reason | Impact on claims |
|---|---|---|---|---|
| DV-001 | 2026-10-17 (M4) | Polynomial and antiderivative answers are compared as exact `{power: coefficient}` dictionaries under a restricted grammar, not with "sympy, 2 s timeout" (RESEARCH_DESIGN.md §5). No answer type uses sympy. The grammar accepts ASCII-digit terms `c`, `cx`, `cx^n` (optionally `c*x`, `x**n`), joined by `+`/`-`, in any order; antiderivatives need a trailing `+ C` | No timeouts and no timing dependence; hostile strings are rejected fast | **Can only lower math-correct**, never raise it. The narrower grammar rejects some forms sympy would accept, e.g. `x^3/3 + C`, `2x^(3)`, `3·x^2`, `C + x^2` (found in M4 code review). The training targets use exactly the canonical form, so the expected effect is small, and it is measured: the error taxonomy reports "unparseable" predictions per arm |
| DV-002 | 2026-10-17 (M4) | Several eval cells hold fewer items than RESEARCH_DESIGN.md §3.2 lists, because the pre-registered ranges contain fewer distinct instances. Recorded per cell in `data/manifests/build.json` → `shortfalls`. test-ID-unseen: arith_pemdas 129, vec_angle 143 (of 200). Block: B1 121, B2 112, B4 81, B6 175, B7 180 (of 200). OOD-same: limit_factor 3, deriv_power 12, limit_infinity 18, algebra_quadratic 21, integral_power 24, arith_fractions 25, integral_definite 45 (of 100). OOD-longer: limit_factor 21, deriv_power 84, integral_power 84 (of 100) | The pre-registered ranges are kept; enlarging them would change the design | Per-template estimates for those cells are low-n and reported with their n. Pooled endpoints are barely affected (test-ID-unseen has 2,672 items; OOD-same has 1,248) |

| DV-003 | 2026-10-17 (M5) | **Server shims kept minimal.** The plan wanted `src/*` to become thin shims over `mathgen/`. Instead, the only `src/` change is the one-line F3 fix in the generator that `/generate` serves (`src/dataset.py`, arith_integer). `src/verifier.py` (`/grade`, `smart_equal`) is unchanged | Swapping in the stricter research oracle (DV-001 grammar) could change how real app users' answers are graded, which is a product decision outside this study. Plan test 12 (server contract, 30/30 pairs) passes, plus a test that served subtraction is unbiased | None on research claims. Baseline A (P1) runs from the `legacy-repro` worktree, which keeps F3 on purpose |

## Part D — Implementation details that `prereg-v1` does not specify (fixed before any training)

| ID | Date | Detail | Choice | Rationale |
|---|---|---|---|---|
| I-001 | 2026-10-17 (M5) | BPE merge budgets | Up to 2,000 text merges and 1,000 digit merges. Each stops early when the best pair occurs fewer than 2 times; ties broken lexicographically | Fitting the 50K fit sample stops early at **400 text merges** and **384 digit merges** in practice. Vocabularies: T-char 89, T-digit 489, T-bpe-num 873. Mean / max tokens per example on test-ID-unseen + OOD-longer: 144.1/239, 82.1/170, 74.6/134 |
| I-002 | 2026-10-17 (M5) | Pre-tokenizer regex | special tokens, then `[0-9]+` \| `[^0-9\s]+` \| `\s+` | Makes RESEARCH_DESIGN.md §4.1's "ASCII digit runs \| other non-space runs \| spaces" concrete |
| I-003 | 2026-10-17 (M5) | Dropout | 0.0 in every arm (legacy used 0.1) | Not pre-registered. Weight decay (0.1) is the only regularizer, so memorization isn't confounded by a second one, and training stays deterministic |
| I-004 | 2026-10-17 (M5) | "Per-item log-likelihood of the gold answer" (RESEARCH_DESIGN.md §5) | Implemented as the gold **completion's** summed NLL and bits per character | The answer span isn't token-aligned across arms (pre-tokenization can merge the opening quote into the first token), so a per-character completion measure is the comparable one |
| I-005 | 2026-10-17 (M5, code review) | Embedding initialization | Token embedding std 0.02; the tied head is skipped by the Linear init | Legacy re-initialised the shared tensor through the head (std ≈ 0.0058), so learned position embeddings started ~3.5× larger than token embeddings: a confound for H6-pe. Loading legacy weights is unaffected |
| I-006 | 2026-10-17 (M5, P0) | Performance | Fused `F.rms_norm` (same math), one RoPE cos/sin table per forward, fused AdamW on CUDA, loss accumulated on the device | P0 measured 0.51 s/step (9.4K tok/s) on battery. Profiling showed elementwise kernels bound by memory bandwidth (~23 GB/s effective) plus 866 launches/step. After the changes: ~0.36 s/step on battery. Numerics are equivalent (legacy-logit parity still holds) |
| I-007 | 2026-10-17 (M5, code review) | Run identity | exp_id carries exact N and steps; reusing an exp_id with a different config raises (only `device`, `eval_every` and `notes` may differ) | Prevents results from being silently reused or mixed |
| I-008 | 2026-10-18 (P0) | GPU determinism | `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, for training and every evaluation (`RunConfig.deterministic`, default on) | P0 runs A and B were not bitwise identical, though their training code is the same. A matched B exactly through step 700, then diverged slightly (max \|Δw\| 0.012, final-loss Δ 4e-4). A ran in an earlier session, on battery and with very little free RAM; the cause was not identified. With the same code and conditions, both modes reproduce bitwise: default B = C, deterministic D = D2 (`research/artifacts/p0_determinism_followup.json`). Only deterministic mode is guaranteed by PyTorch. It picks different kernels (B ≠ D) and costs ≈ 7% throughput (0.0594 → 0.0634 s/step). Adopted before any study run |
| I-009 | 2026-10-18 (P0) | Run record: wall clock and peak VRAM | `runs/<id>/train_stats.json`: training wall time summed over the logged intervals of all sessions, the last session's wall time, and that session's peak VRAM. `final.pt` and P3's `p3_val.json` are written atomically | RESEARCH_DESIGN.md §4.3 lists wall clock and peak VRAM in the run record, but the M5 code didn't write them. The atomic writes come from the review of commit 118709d: a half-written `final.pt` would make a resumed pipeline skip the run and then crash |
| I-010 | 2026-10-18 (during P3, before P4) | Eval wall clock | `eval_run` records `eval_wall_s` (model and data loading included) in `eval.json` | Needed for the G3 cost projection. File timestamps are rewritten whenever a run is re-evaluated, which happens on every relaunch of `pilots.py p4`. Changes no scored output |
| I-011 | 2026-10-19 (after G3, before any core run) | Core-grid execution (`scripts/core_grid.py`) | Stage order as pre-registered. Within a stage, each arm runs seeds 0, 1, 2 before the next arm; C-data goes N = 2K → 8K → 32K. A failed run is retried twice (it resumes from its checkpoint), then the grid stops instead of skipping ahead. Optional `--stop-by HH:MM`: no run starts if the G3 projection for its arm, plus 10%, would end after that time | RESEARCH_DESIGN.md §8 fixes only the stage order. Arm-major order completes T-bpe-num over all three paired seeds (C1, C2) first. Order and stop times affect only when a run happens, not its config, data or seed |

| I-012 | 2026-10-19 (after G3; the code was written and tagged `analysis-v1` before any core run finished) | Operational details of the §6/§7 analysis (`src/mathgen/stats/`, `scripts/analyze.py`) | (1) **Pairing:** items matched by instance key within a seed. A run counts once its `eval.json` exists. (2) **Bootstrap:** seeds resampled with replacement, then items within each drawn seed, independently per draw. Percentile intervals; 10,000 resamples. Fixed seeds, so results are reproducible. (3) **CMH (C1–C9):** McNemar on discordant pairs pooled over seeds, which is CMH with each pair as a stratum. Two-sided, no continuity correction. (4) **Bootstrap p (C10–C12):** two-sided, 2 · min(P(Δ* ≤ 0), P(Δ* ≥ 0)). (5) **Directional predictions** (C1, C3, C5–C7, C9, C10) are tested two-sided; an effect is labelled as predicted or opposite to prediction. (6) **Holm** over C1–C11 with m = 11 at all times; a pending test counts as p = 1. (7) **C7** uses every OOD-longer item (G- and M-set), as P4's OOD-longer seed SD did. (8) **C10** uses G-set train-recall items at each N (each run's own recall sample) and the shared test-ID-unseen items, seeds 0–2. (9) **C12** is matched by template: the mean over the 7 block templates of (block accuracy − that template's test-ID-unseen accuracy), each template weighted equally, over REF's 5 seeds (§7.6: REF has 5). C12 has no Holm test, so by §7.5 it can only end "equivalent" or "inconclusive"; Δ and CIs are reported alongside. (10) **H5 learning curve:** seeds 0–2 at every N, including 128K. | §6/§7 fix the estimator, tests and decision rule but not these mechanics. REF's pooled P4 numbers (block 39.4% vs test-ID-unseen 92.0%) were known when (9) was chosen. Template matching is chosen because the pooled comparison mixes templates with different difficulty and block sizes. The pooled version is reported as exploratory `E-C12-pooled`, so the choice is visible. (7) and (10) avoid mixing item sets or seed counts within one comparison. Two-sided tests are the conservative reading of an unspecified sidedness |

## G3 — Core grid approved (2026-10-19, ~22:10)

The user approved G3 with the recommended set (`PILOT_REPORT.md` §10), answered in the session before the first core run:

1. Core grid approved: 36 runs, ≈ 17.9 GPU-h, in the pre-registered order C-tok → C-dec → C-arch → C-af → C-data → C-dtok.
2. **D-006: C-dtok kept** (T-bpe-num at N = 8K × 3), so H5-tok (C11) stays testable.
3. P4 gate not triggered; no arms are cut.
4. **SESOI = 2.00 pp, frozen** (Part C).
5. LR grid kept as pre-registered. **No exploratory LR-edge run** (the user chose the set without it).
6. 3 seeds per arm, as pre-registered. Stretch S2 still needs its own approval.
7. P1 and the core grid run in a console detached from Claude Code, so its low-memory guard doesn't apply.

## Part C — Values set by pre-registered rules

| Quantity | Rule (RESEARCH_DESIGN.md) | Value | Measured in | Evidence |
|---|---|---|---|---|
| Context length | §4.2: smallest power of two ≥ the longest T-char sequence over all built splits, min 256 | **256** (longest = 239: mat_mul OOD-longer) | M4 build, 2026-10-17 | `data/manifests/build.json` → `context`. D-013 had expected ~512; the legacy overflow came from `\uXXXX` escapes, which data v1 doesn't produce |
| Step budget S | §4.3: smallest checkpoint with val acc ≥ 98% of best (30K-step REF run, eval every 2.5K), rounded up to 2.5K, clamped to [10K, 30K] | **27,500** (best 93.3% at 30K; 92.4% at 27.5K ≥ 91.5%) | P2, 2026-10-18, `runs/p2-ref-s0-st30000` | `research/artifacts/p2_budget.json`. The curve was still rising at 30K, so S reflects the 98% rule near the upper clamp, not a plateau. 0.3·S = 8,250 → P3 used 8,200 (`round(82.5) * 100`, half-to-even) |
| Per-arm learning rate | §4.3: LR ∈ {5e-4, 1e-3, 2e-3} at 0.3·S, seed 0; lowest final val completion loss, ties within 1% → lower LR | **ref 5e-4, char 5e-4, bpe_num 5e-4, none 5e-4, learned 1e-3, gelu 1e-3**. answer_first, dec_db and dec_bd take REF's (5e-4) | P3, 2026-10-18, `runs/p3-*-s0-st8200-lr*` (18 runs) | `research/artifacts/p3_lr_sweep.json`; written into `configs/arms/*.yaml`. **4 of 6 arms chose the lowest LR in the grid**, so their optimum may lie below it. The grid is kept as pre-registered and this is reported as a limitation. Learned (0.0135 vs 0.0140) and gelu (0.0173 vs 0.0195 and 0.0205) have interior optima |
| SESOI | §7.4: max(2 pp, 2 × REF seed SD of the primary endpoint) | **2.00 pp** (seed SD 0.84 pp → 2 × SD = 1.67 pp, below the 2 pp floor). Computed from P4; **frozen at G3, 2026-10-19, before any core run** | P4, 2026-10-18, `runs/ref-s{0..4}-n128000-st27500` | `research/artifacts/p4_seed_variance.json`. P4 gate (OOD-longer SD > 5 pp): not triggered, SD 0.13 pp, at a floor (all seeds 0.1–0.4%) |

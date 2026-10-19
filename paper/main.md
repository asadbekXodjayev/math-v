# Does the single-digit tokenization advantage transfer beyond integer arithmetic? A pre-registered, multi-seed study of memorization and generalization in ~5M-parameter Transformers

**Status: skeleton (M10).** Drafted 2026-10-19 from the pre-registration (`research/RESEARCH_DESIGN.md`, tag `prereg-v1`), the literature review (M2) and the pilot report (M6). Every number in Results and Discussion must come from a generated artifact (`research/artifacts/analysis_tables.md`, `error_tables.md`, `paper/figures/`). Placeholders are marked **[PENDING: …]** and say where the number will come from. Nothing in Results is filled before the user's G4 review. Before Results are written, the novelty search is re-run (`research/RESEARCH_GAP.md` §5).

---

## Abstract

**[PENDING: written last, after G4.]**

---

## 1. Introduction

Number tokenization strongly affects how well a Transformer trained from scratch learns arithmetic. Splitting numbers into single digits is consistently the most data-efficient choice (Zhou et al., 2024; Yang et al., 2025; Baeumel et al., 2026). Almost all of that evidence comes from integer addition and multiplication. It comes from one task per model, mostly in models of 70M parameters or more, and mostly without seed variance. The closest small-scale study (Baeumel et al., 2026: ≈3.4M parameters, 10 seeds) covers three-digit addition only. It locates the effect on the output side.

Separately, small from-scratch models are known to generalize to unseen operands *within* the trained range and to fail *beyond* it (Nogueira et al., 2021; Lee et al., 2024). Accuracy on a synthetic test set is only evidence of generalization if the test instances were not seen in training. This project began with an audit of our own earlier model. It found that 48.8% of its validation samples were character-identical to training samples, and that its headline accuracy came from memorization and self-consistency (§2.1).

We ask three questions about ~5M-parameter decoder-only models trained from scratch on 23 structured-math templates in four families (integer arithmetic, fractions, 2×2 linear algebra, power-rule calculus and limits):

- **RQ-A:** Does the single-digit advantage hold for structured families beyond integer arithmetic? How does it change with the number of distinct training examples? Is it an output-side effect?
- **RQ-B:** How large is the accuracy gap between *seen* and *unseen* instances, and how does it depend on coverage of the instance space?
- **RQ-C:** Which effects survive held-out value blocks inside the trained range, and which collapse on out-of-range operands?

Secondary: positional encoding (RoPE, learned, none), feed-forward type (SwiGLU, GELU) and answer position (hints-first, answer-first).

**Contribution, stated plainly.** This is a controlled, multi-seed, pre-registered **replication and extension**, not a new method or phenomenon. The integer-arithmetic tokenization result is a replication with its prediction fixed in advance. The open part is whether that result, and the known within-range/out-of-range pattern, transfer to a broader structured-math distribution at very small scale, measured with instance-level splits and explicit accounting of memorization. Null and equivalence results are informative here and are reported as such.

**[PENDING: one paragraph summarizing the main results, after G4.]**

## 2. Background and related work

**[PENDING: condensed from `research/LITERATURE_REVIEW.md` and `research/RELATED_WORK_TABLE.md`. Re-run the novelty search first.]** Planned structure:

- **Number tokenization and arithmetic:** Nogueira et al. (2021); Thawani et al. (2021); Singh & Strouse (2024); Zhou et al. (2024); Yang et al. (2025); Kreitner et al. (2025); Baeumel et al. (2026, output-side locus).
- **Length and operand generalization:** Anil et al. (2022); Lee et al. (2024); McLeish et al. (2024); Kazemnejad et al. (2023, NoPE); Welleck et al. (2022).
- **Memorization and data repetition:** Feldman (2020); Carlini et al. (2023); Tirumala et al. (2022); Hernandez et al. (2022); Charton & Kempe (2024).
- **Scratchpads and answer position:** Nye et al. (2021); Lee et al. (2024).
- **Seed variance and reporting:** Bouthillier et al. (2021); Dodge et al. (2019); Pineau et al. (2021).

### 2.1 Why this study exists: the audit of the earlier model

The earlier MathGen model was a 34.2M-parameter decoder trained on the same 23 generators. It reported 79.3% and 81.7% accuracy. A seeded re-measurement (`research/REPOSITORY_AUDIT.md`) found five problems:

- leakage: 48.8% of validation samples were identical to a training sample, and some templates have only 5–27 distinct instances;
- the model chose its own questions at temperature 0.7, and unparseable outputs were dropped from the denominator;
- a subtraction generator bug made 51.3% of subtraction items `x − x = 0`;
- a train-loss logging bug produced an apparent 10× generalization gap;
- the "digit tokenization helps" comparison was not significant (p = 0.53), with data size, epochs and eval size all different between runs.

The present design removes each of these confounds. The earlier model is reproduced as Baseline A for provenance only.

## 3. Study design

All choices below were fixed before any confirmatory run, in `RESEARCH_DESIGN.md` (tag `prereg-v1`). The values left to pre-registered rules were set by pilots P2–P4. Every later deviation is listed in `research/decisions.md`.

### 3.1 Task and data

- **Task:** conditional solving. The prompt is a question; the target is a JSON object `{"hints": [...], "answerKey": ...}`; loss is on the completion only. Decoding is greedy.
- **Scoring:** an independent oracle re-derives each answer from the question text and compares it as integer, rational, decimal (|Δ| ≤ 5e-5), surd, multiset, matrix or exact polynomial-term dictionary. Malformed JSON, truncation or an unparseable answer counts as wrong.
- **Data v1:** 23 templates in four families.
  - Instances are assigned to train / val / test pools by a hash of their instance key, so no test instance can appear in training.
  - Templates with an instance space of at least 500 form the **G-set** (14 templates), which carries the primary endpoint. The 9 smaller ones form the M-set, used for memorization accounting.
- **Eval splits:**
  - *test-ID-unseen*: unseen instances inside the trained ranges; the primary endpoint;
  - *block*: seven held-out value regions inside the trained ranges, one or more per family;
  - *OOD-same*: operands outside the trained range, same length;
  - *OOD-longer*: operands with more digits;
  - *train-recall*: instances from each run's own training set.
- **Data size:** each run sees N distinct training examples (N ∈ {2K, 8K, 32K, 128K}), sampled per seed.

### 3.2 Arms

- **Reference (REF):** decoder-only, d = 256, 6 layers, 4 heads, pre-norm RMSNorm, RoPE, SwiGLU (d_ff = 688), tied embeddings; ≈4.7M non-embedding parameters. T-digit tokenizer: BPE on text, single digits for numbers.
- **Tokenization:**
  - T-char (single characters);
  - T-bpe-num (T-digit's merges plus merges inside digit runs);
  - two decoupled arms that bpe-merge numbers on one side only: D-in/B-out and B-in/D-out. They separate input-side from output-side effects.
- **Architecture:** learned or no positional encoding; GELU FFN (d_ff = 1032). Non-embedding parameter counts are matched within 1%.
- **Answer position:** answer-first (`{"answerKey": ..., "hints": [...]}`).

### 3.3 Training

- **Optimizer:** AdamW (β = 0.9/0.95, weight decay 0.1), cosine schedule with 5% warmup, batch 64, bf16, deterministic GPU kernels.
- **Fixed compute:** every arm trains for the same **S = 27,500** steps. S was set by pilot P2's pre-registered rule. The validation curve was still rising at 30K steps, so arms are compared at a fixed budget, not at convergence.
- **Learning rate:** per arm, chosen by pilot P3 from {5e-4, 1e-3, 2e-3} on validation completion loss. Four of six arms chose the lowest value.
- **Seeds:** REF has 5; every other arm has 3, paired with REF's seeds 0–2. A seed fixes data sampling, data order and initialization.
- **Hardware:** one RTX 3050 Laptop GPU (4 GB).

### 3.4 Confirmatory contrasts and decision rule

Twelve contrasts were pre-registered (Table 1):

- **Tokenization:** C1 (integer replication), C2 (structured families), C3 (output vs input side), C4 (digit vs char), C11 (does the tokenization effect change with N).
- **Positional encoding:** C5–C6 in distribution; C7 on longer operands.
- **FFN:** C8.
- **Answer position:** C9.
- **Memorization:** C10 (the seen/unseen gap at N = 2K vs 128K).
- **Block holdout:** C12 (block accuracy vs unseen accuracy, REF).

The analysis:

- **Estimate:** Δ is the mean over seeds of the paired per-item difference. Its 95% CI comes from a hierarchical bootstrap over seeds and items (10,000 resamples). Items are resampled once per draw for all seeds, because the eval items are shared across seeds (DV-004; the nested variant is reported as a sensitivity check).
- **Tests:** a seed-stratified Cochran–Mantel–Haenszel test (C1–C9), or a two-sided bootstrap p (C10–C12). Holm correction across C1–C11.
- **SESOI** = max(2 pp, 2 × REF's seed SD) = **2.00 pp** (pilot P4).
- **Effect claim:** requires the same sign in every paired seed, a Holm-adjusted p < .05 and |Δ| > SESOI.
- **Equivalence claim** (C2, C4, C8, C12): requires the 90% CI inside ±SESOI.
- Anything else is **inconclusive**.

The analysis code was frozen (tag `analysis-v1`) before any arm's confirmatory run finished.

## 4. Results

**[PENDING: G4.]** Every number comes from the generated tables.

- **4.1 Pilot facts that frame the results.** From `PILOT_REPORT.md`:
  - S = 27,500;
  - REF seed SD on the primary endpoint 0.84 pp;
  - REF over 5 seeds: train-recall 99.7%, test-ID-unseen 92.0%, block 39.4%, OOD-same 19.2%, OOD-longer 0.3%.
  - These are pilot descriptives, already public in `PILOT_REPORT.md`; they are not confirmatory tests.
- **4.2 Confirmatory contrasts.** Table 1 = `analysis_tables.md` "Confirmatory contrasts"; Figure 1 = `paper/figures/contrasts`. **[PENDING]**
- **4.3 Tokenization beyond integers (RQ-A):** C1, C2 and its per-family breakdown, C3, C4, C11, and the zero-divergence negative control. **[PENDING]**
- **4.4 Memorization and coverage (RQ-B):** C10, the learning curve (Figure `learning_curve`) and M-set train-recall. **[PENDING]**
- **4.5 Held-out blocks and out-of-range operands (RQ-C):** C12, the H4b collapse per arm (Figure `splits`) and C7. **[PENDING]**
- **4.6 Architecture and answer position:** C5, C6, C8, C9 (and its step-count split). **[PENDING]**
- **4.7 Errors:** the error mix per arm (Figure `error_mix`, `error_tables.md`) and the mat_mul row-1/row-2 diagnostic. **[PENDING]**
- **4.8 Robustness:** verdicts under the nested-bootstrap CI and under the bootstrap p in place of CMH (`analysis_tables.md` "Robustness"). **[PENDING]**
- **4.9 Baseline A (provenance):** the 34M legacy reproduction (P1), labelled not comparable. **[PENDING]**

## 5. Discussion

**[PENDING: G4.]** Planned questions:

- What does transfer (or failure to transfer) of the single-digit advantage say about where the effect comes from?
- How much of in-range "generalization" survives held-out blocks?
- What does a ~5M-parameter model at a fixed 27.5K-step budget fail to show that a larger or longer-trained model might?

## 6. Limitations

Known before results:

1. **Compute is fixed, not run to convergence.** S comes from a curve still rising at 30K steps, so slower-learning arms are compared before they finish learning (P2).
2. **The LR grid may be too high at its low end.** Four of six arms chose its lowest value (P3), so they may be under-tuned relative to learned and GELU, which matters most for C5–C8.
3. **C7 sits near a floor.** REF scores 0.3% on OOD-longer, so C7 can only detect an effect if no-PE reaches about 2.3%.
4. **Some endpoints are noisier than the SESOI.** With 3 seeds, the same-sign rule makes contrasts on block and OOD-same (seed SD ≈ 3 pp) more likely to end inconclusive.
5. **Scale is small.** One small scale, one hardware setup and synthetic templates. Nothing here licenses claims about large language models.
6. **Positions are borrowed.** Three arms (answer-first and the two decoupled arms) take REF's LR without their own sweep.
7. **Analysis deviations.** The analysis deviates from the literal pre-registration in one place (DV-004, crossed bootstrap; more conservative). Several operational details were fixed after G3 but before any arm's results (I-012). C12's template matching was chosen while REF's pooled block numbers were known.

## 7. Reproducibility

Code, configs, data manifests (sha256 of every built file), tokenizers, run records (config, git hash, pip freeze, data and tokenizer checksums), pilot artifacts and the decision log are in the repository. Weights are not committed; their hashes are in `research/artifacts/CHECKPOINTS.sha256`. Commands: README §7.

## References

From `research/REFERENCES.bib` (keys: baeumel2026output, zhou2024numeral, yang2024numbercookbook, nogueira2021investigating, lee2023teaching, kazemnejad2023nope, mcleish2024abacus, anil2022length, welleck2022brittleness, feldman2020memorization, carlini2023quantifying, tirumala2022memorization, hernandez2022repeated, charton2024repeated, nye2021scratchpad, bouthillier2021variance, dodge2019showyourwork, pineau2021reproducibility, thawani2021representing, singh2024tokenization, kreitner2025bittokens). **[PENDING: formatted list, after the novelty re-check.]**

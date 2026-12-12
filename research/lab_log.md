# Lab log

Append-only, newest entries last. Record only what was actually run, with the commands and their real outcomes. Failed attempts and deviations are logged too.

---

## 2026-10-14 — M1 repository audit

- **Provenance:** `git init`; committed the legacy tree untouched as `ea6caf9` and tagged it `legacy-v0`. `.gitignore` excludes `*.pt`, `.venv/`, `runs/` and `data/*` (except manifests and cards). Checkpoint and tokenizer sha256 hashes are in `research/artifacts/CHECKPOINTS.sha256`.
- **Probe:** `python -B research/audit_scripts/audit_probe.py` (system Python 3.14.2, torch 2.12.0+cpu). It reproduced findings F1–F9; results are in `research/artifacts/audit_results.json`. Full write-up: `research/REPOSITORY_AUDIT.md`.
- **Corrections to my own planning notes** (found by measurement):
  - the generator has **23** templates, not 22;
  - the baseline_v2 tokenizer has **6,031** tokens. The "6,009" in `train_run.log` belongs to a different run that crashed.
- **New finding during the audit:** `sympy` is imported by `src/verifier.py` but not declared in `requirements.txt`. It's only installed because torch depends on it.
- **Environment:** created `.venv` (Python 3.14.2), with torch 2.11.0+cu128 from the cu128 index. `torch.cuda.is_available()` is True and bf16 is supported. Pinned with `pip freeze > requirements.lock` (39 packages).
- **Probe rerun in the venv:** same F1–F7/F9 numbers as the system-Python debug run. F8 was re-measured on real (topic, difficulty) prompts, because the first version used a dummy topic string and under-counted lengths:
  - escapes in 84.3% of samples;
  - 45.0% of char-level samples are longer than 257 chars.
- **CUDA check:** legacy `best.pt` generates on the GPU. The `cudaErrorUnknown` comment in `src/server.py` is stale for this driver and torch combination.
- **Server smoke** (`research/audit_scripts/server_smoke.py`, FastAPI TestClient): `/health` ok; `/generate` valid for 30/30 topic × difficulty pairs on the generator source and 3/3 on the model source.
- **Repo changes after `legacy-v0`:** an audit notice at the top of the README (claims corrected, nothing rewritten); `research/` (audit report, scripts, artifacts, this log); `requirements.lock`. No changes to `src/`.
- **Gate G1:** stopped here for user review of `research/REPOSITORY_AUDIT.md`.

---

## 2026-10-17 — M2 literature review and research gap

- **Gate G1:** the user said "resume the task" after the G1 stop. I read this as approval of the M1 audit and started M2. M2 involves no code changes to `src/` and no GPU work.
- **Outputs:**
  - `research/LITERATURE_REVIEW.md`
  - `research/RELATED_WORK_TABLE.md` (part B generated)
  - `research/RESEARCH_GAP.md`
  - `research/REFERENCES.bib` (generated)
  - tooling in `research/lit_scripts/` (`candidates.json`, `verify_refs.py`, `build_bib.py`)
  - evidence in `research/artifacts/m2_*`
- **Verification:** `.venv/Scripts/python.exe -B research/lit_scripts/verify_refs.py`. **92/92** references found and title-matched against arXiv API / Crossref / official page.
  - The first run flagged 1 title: xVal had been renamed on arXiv after v1. Corrected.
  - `build_bib.py` refuses to build if any reference fails verification.
- **Search:** 75-paper seed list from prior knowledge, plus a delegated novelty search:
  - 102 arXiv API queries (≤50 hits each, title-screened) and 12 web searches;
  - 30 shortlisted, of which 13 were already in the seed list;
  - 15 of the 17 new ones included; 2 out of scope (2604.27551, 2604.13082);
  - 2 more added via a Crossref follow-up of one unverified hit (MDPI DOI 10.3390/electronics15091847; arXiv 2511.10566).
- **Full text:** 12 closest papers read by a delegated agent. Its 227 quotes of 25+ characters were machine-checked against the fetched text. I checked 6 more by full-text search.
- **Tool problems (logged so they aren't repeated):**
  - DBLP and OpenReview APIs now sit behind bot challenges; not usable from scripts.
  - Semantic Scholar's per-paper endpoint returned 429; the batch endpoint works.
  - Semantic Scholar venues proved unreliable: the year is usually the arXiv year, and SCAN is listed as ICLR while the authors' arXiv note says ICML 2018. Not used.
  - OpenAlex's free daily budget ran out during the search agent's run. Citation counts are deliberately not used.
  - A first verification run that included the DBLP step hung and was killed (two `verify_refs.py` processes, PIDs 21212/12388).
- **Corrections to delegated-agent reports, found by checking sources:**
  - "Are Non-BPE Tokenizers Ready to Improve LLM Numeracy?" is listed under the 3rd AI for Math **Workshop** at ICML 2026, not the main track.
  - BitTokens' "small" models are 117M parameters.
  - Kasliwal 2026 trains arithmetic after WikiText-103 pre-training and uses a single seed.
- **Key findings for M3** (details in the review §0 and §4):
  - Single-digit > multi-digit tokenization is established for **integer** arithmetic from scratch, and is output-side (Baeumel et al. 2026, ≈3.4M parameters, 10 seeds).
  - Extrapolation to larger operands fails by default.
  - RoPE is best in-distribution, NoPE/ALiBi best for length OOD.
  - MathGen hints are worked solutions ending in the answer, so hints-first ≈ scratchpad.
- **Gap:** no study crosses tokenization with instance-level seen/unseen/held-out-value/larger-operand splits on multi-family structured math in sub-10M from-scratch models with seeds. Checked against Baeumel 2026, Zhou 2024 and Number Cookbook (plus Lee 2023, Saxton 2019, Kasliwal 2026).
- **Proposed, not adopted:**
  - RQ v2 (`RESEARCH_GAP.md` §6), which re-weights the emphasis to "does the integer result transfer beyond integers" plus memorization accounting;
  - hypothesis splits H4a/H4b and H6-pe;
  - new H2 (tokenizer × data budget);
  - optional decoupled input/output tokenization check (+6 runs).
  These need user approval at G2.
- **Repo changes:** only new files under `research/` and this log entry. No changes to `src/` or the README.
- **Venues (added after the entry above):** a delegated pass confirmed venues on official pages. 64/92 references now cite a confirmed venue (60 official page, 4 publisher Crossref records); 28 are cited as arXiv. Semantic Scholar's venue hint disagreed with the official page for 33 of the 58 checked. Evidence: `research/artifacts/m2_venue_checks.json`, merged by `research/lit_scripts/merge_venues.py`.
- **Correction to my own M2 text:** `RESEARCH_GAP.md` §6 first said the H2 and H5 labels were unused. The approved plan defines H2 (digit vs char) and H5 (data efficiency), so the table was renumbered to the plan's H1–H6 + C-AF.

---

## 2026-10-17 — User decisions after M2 (asked via /idea-loop)

- **Loop scope:** "MathGen to G3". Run M3 (pre-registration) → M4 (data v1 + oracle, tests) → M5 (framework, P0, P1) → M6 (pilots P2–P4) autonomously, then stop at G3 before the core grid. Choosing to continue past M3 is treated as approval of G2. **G3 still needs an explicit go.**
- **RQ:** "Adopt RQ v2 + all". This adopts RQ v2 (`RESEARCH_GAP.md` §6), the hypothesis refinements (H1a/b/c, H4a/b, H5-tok, H6-pe/ffn) and proposals P-a…P-i, including P-b, the decoupled input/output tokenization check (+6 runs).

---

## 2026-10-17 — M3 pre-registration

- **Outputs:**
  - `research/RESEARCH_DESIGN.md`: RQ v2, task and format, data v1 (families, G/M sets, hash pools, 7 block regions, OOD rule and ranges), arms, training protocol rules, metrics, 12 contrasts, decision rule, run matrix;
  - `research/decisions.md`: D-001…D-015, where the frozen design differs from the original plan.
- **Values set by rule, not frozen now:** context length (M4 measurement), step budget S (P2), per-arm LR (P3), SESOI (P4 → G3).
- **Run matrix:** 61 runs through the core (≈ 21 GPU-h, plan estimates) vs 52 in the original plan. The increase is C-dec (+6, adopted P-b) and C-dtok (+3, needed to test the adopted H5-tok). D-006 is flagged for G3.
- **G2:** treated as approved by the user's "MathGen to G3" choice (see the entry above). Tag `prereg-v1` marks the frozen design.

---

## 2026-10-17 — M4 data v1 and oracle integrity

- **Code (test-first; each test was watched failing before implementation):**
  - `src/mathgen/data/`: `templates.py` (23 ports), `ranges.py`, `splits.py`, `formats.py`, `build.py`, `config.py`;
  - `src/mathgen/eval/oracle.py`;
  - `configs/base.yaml`, `scripts/build_data.py`, `pyproject.toml` (pytest config), `.gitattributes` (LF).
- **Tests:** `tests/test_oracle.py`, `tests/test_templates.py`, `tests/test_data.py`. `pytest`: **243 passed, 10 skipped**. The skips are the 5 templates with no OOD-same range, × 2 tests.
  - Byte-for-byte parity with the legacy generators on 200 ID and OOD draws per template (legacy fed the same operands through a scripted `random`).
  - Generator vs oracle agreement on 2,000 draws per template per split.
  - F3 fix: a == b at 1/29 ± 0.005 over 150K draws.
  - Space sizes equal the M1 audit; G/M split equals the pre-registration.
  - Block predicates; determinism (byte-identical manifest); split integrity; nested training subsets; uniform templates.
- **Build:** `.venv/Scripts/python.exe -B scripts/build_data.py --config configs/base.yaml`, ~40 s.
  - Run twice → `cmp` of `data/manifests/build.json`: **identical**.
  - **697,822 items, 0 oracle disagreements.**
  - Eval sizes: test-ID-unseen 2,672; val 644; block 1,069; OOD-same 1,248; OOD-longer 2,189. Train 5 × 128K; fit 50K.
  - Subtraction a == b in seed-0 training data: 3.02% (n = 1,955; expected 3.45%; legacy 51.3%).
- **Context length (rule):** longest T-char sequence = 239 → **256**. I had expected ~512 (D-013); the difference is the removed `\uXXXX` escapes. Logged in `decisions.md` Part C.
- **Code review (REVIEW gate, `/code-review medium`)** found 10 issues; all fixed with failing tests first:
  - oracle crash on `1/00x`;
  - dangling `*` accepted;
  - Unicode digits accepted;
  - DV-001 over-claimed equivalence (rewritten: the narrower grammar can only lower scores);
  - block-before-M-set ordering in `pool()`, plus a G-set assertion;
  - silent eval-cell shortfalls (now recorded; DV-002);
  - CLI path resolution;
  - CRLF-dependent hashes (normalized, plus `.gitattributes`);
  - a determinism test that compared only part of the manifest;
  - repeated enumeration.
- **Deviations:** DV-001 (no sympy in scoring) and DV-002 (small eval cells). Both are in `research/decisions.md`.

---

## 2026-10-17 — M5 framework (built), P0 interrupted

- **Built, test-first:** tokenizer arms, model arms, training loop, decoding/eval, pilot scripts, Baseline A scorer, the `legacy-repro` worktree (2 commits on branch `legacy-repro`), served F3 fix. Full suite: **all passing**. Plan tests 1–12 are covered.
- **Code review (M5):** 10 findings, all fixed with failing tests first; see `decisions.md` I-005…I-007 and DV-003.
- **P0 run A** (`runs/p0-ref-s0-st1000-a`): completed 1,000 steps on GPU.
  - Final train loss 0.076; ~13.9K tok/s, ~0.35 s/step **on battery power**.
  - Profiling found elementwise kernels bound by memory bandwidth, consistent with a throttled laptop GPU (BatteryStatus = 1). See I-006.
- **P0 run B was stopped by Claude Code because system memory was critically low** (0.7 GB free of 7.6 GB). It had only just started.
  - P0 is therefore incomplete: the determinism comparison and eval timing have not been measured.
  - Not restarted automatically.
- **Before resuming pilots:** connect AC power and free RAM (close other apps).

---

## 2026-10-18 — P0 complete (on AC power)

- The user resumed the task and left the session to run unattended ("you have permission"). The scope is unchanged: pilots P0–P4, then **stop at G3**.
- **Memory:** free RAM was 0.9 GB with nothing of ours running. I measured a training process at ~0.9 GB working set before the model, of which ~0.2 GB was raw item dicts. Cuts (commit 118709d):
  - training drops the item dicts after encoding;
  - eval drops the train list after sampling recall items;
  - P3's orchestrator no longer initialises CUDA (~0.6 GB).
  - Code review of that commit: no blocking defects. Its two robustness points (atomic `final.pt` and `p3_val.json`) are applied (I-009).
- **Throughput on AC: 0.059 s/step (82K tok/s)**, ~6× faster than on battery (0.35 s/step). The plan's 13–25 min per 15K-step run now holds (~15 min).
- **Determinism, the main P0 finding:**
  - Runs A and B were **not** bitwise identical: A matched B through step 700, then drifted (max |Δw| 0.012).
  - Their training code is the same; the commits differ only by two `del` lines. A ran on battery with very little free RAM in the earlier session. I could not identify the cause.
  - Follow-up runs: B = C bitwise (default kernels, same conditions) and D = D2 bitwise (deterministic mode). B ≠ D, because deterministic mode picks other kernels; it costs ~7%.
  - **Decision I-008:** every study run, and every evaluation, uses torch's deterministic mode. It is the only mode PyTorch guarantees, and no study run had started yet.
- **Eval timing:** all 11,195 eval items in ~58–67 s per run. Two evaluations of the same run gave byte-identical records. Peak VRAM: 796 MB training, 593 MB eval.
- **Added (I-009):** each run writes `train_stats.json` (wall clock and peak VRAM, as §4.3 requires).
- Full suite: 293 passed, 10 skipped.

---

## 2026-10-18 — P2 interrupted (low system memory)

- P2 (`runs/p2-ref-s0-st30000`) reached step 7,000 of 30,000 on AC power. **Claude Code then stopped it because system memory was critically low** while the session was idle.
- Saved state: checkpoint at step 5,000 (resume loses ~2K steps, about 2 min). Val accuracy so far: 46.3% at 2.5K, 62.1% at 5K (n = 644). These are partial, so S is not set yet.
- Not restarted automatically: the stop notice says to restart only when the user asks. Free RAM after the stop: 1.4 GB of 7.6 GB.
- To resume, either:
  - restart Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` in its environment, or
  - run `scripts/pilots.py p2 p3 p4 p1` from a separate terminal (every run resumes from its checkpoint).

  Closing other memory-heavy apps also helps.

---

## 2026-10-18 — Pilot chain: resume crash fixed, then a third memory stop

- **First relaunch failed at once:** resuming P2 raised `RNG state must be a torch.ByteTensor`. The checkpoint had been loaded with `map_location=cuda`, which moved the CPU RNG state onto the GPU. Fixed test-first (commit ee2bffa): checkpoints now load on the CPU, and a CUDA resume test checks bitwise equality with an uninterrupted run.
- **Second relaunch:**
  - P2 resumed from step 5,000 and finished: val accuracy rose to 93.3% at 30K → **S = 27,500**.
  - P3 completed 9 of 18 runs (REF, T-char and T-bpe-num at all three LRs).
- At ~12:55 Claude Code stopped the chain because system memory was critically low. The 10th run, `p3-learned-s0-st8200-lr0.0005`, has a checkpoint at step 2,500. Not restarted automatically.
- Observation for the report: **all three tokenizer arms chose the lowest LR in the pre-registered grid (5e-4)**, so their optimum may lie below it. The grid is kept as pre-registered; this will be reported as a limitation.

---

## 2026-10-18 — Pilot chain relaunched; core grid is 36 runs

- The user closed the other apps (free RAM 3.1 GB) and asked to continue. Relaunched `scripts/pilots.py p3 p4 p1`; P3 resumes `p3-learned-s0-st8200-lr0.0005` from step 2,500 and skips the 9 finished runs.
- **Correction to my earlier notes:** the core grid after G3 is **36 runs** (RESEARCH_DESIGN.md §8: C-tok 6, C-dec 6, C-arch 9, C-af 3, C-data 9, C-dtok 3), not 42. The 61 runs "through the core" also count P1–P4. A new test pins the 36 in `scripts/pilot_report.py`.
- `scripts/pilot_report.py` now writes `research/artifacts/pilot_tables.md` (UTF-8) instead of printing, and once P4 exists it projects REF's training time from the P4 runs at S rather than the shorter P3 runs.
- Note for the report: the P2 val curve was still rising at 30K (92.4% at 27.5K, 93.3% at 30K). S = 27,500 comes from the 98% rule near the upper clamp, not from a plateau.
- A code review of `pilot_report.py` found that it read eval time from file timestamps. Re-evaluating a run (which every relaunch of `pilots.py p4` does) would have inflated the G3 projection, and a test reproduced it: 300 min of eval per run instead of 1. Fixed test-first:
  - `eval_run` now records `eval_wall_s` in `eval.json`. P4 runs start in fresh processes, so they pick this up.
  - Every arm's speed is scaled by REF's speed at S over its P3 speed, so all rows share one measurement condition.
  - Per-run overhead outside the step loop is now included.
  - S comes from the P4 artifact, and run names come from `pilots.py`.
  - Hand-typed facts are now read from the artifacts.
- Only the touched tests were run (eval wall time and determinism, 5 report tests: all pass). The full suite reads the training set and uses the GPU, so it waits until the pilot chain has finished, to avoid another low-memory stop.

---

## 2026-10-18 — P3 complete; P4 seed 0 done; fourth memory stop at ~18:25

- **P3 finished** (18 runs). Chosen LRs: ref, char, bpe_num and none 5e-4 (the lowest in the grid); learned and gelu 1e-3 (interior optima). They are written into `configs/arms/*.yaml` and decisions.md Part C.
- **P4 seed 0** (`ref-s0-n128000-st27500`) trained and was evaluated:
  - 1,739 s of training (0.0632 s/step); eval 61 s, now recorded by `eval_run` (I-010).
  - One seed only, so this is not the P4 result. test-ID-unseen 93.0% (primary, G-set), val 93.3%, train-recall 99.97%, block 38.4%, OOD-same 22.4%, OOD-longer 0.4%.
- **Fourth stop:** at ~18:25 Claude Code stopped the chain because system memory was critically low. P4 seed 1 has a checkpoint at step 5,000. Free RAM after the stop was 2.7 GB and no other large app was open, so the trigger is unclear. Not restarted automatically.
- Interim G3 projection from the P3 speeds and P0's eval time: **36 runs ≈ 18.1 GPU-h**. P4 will replace the REF numbers.
- Full suite while nothing was training: **300 passed, 10 skipped**.
- P4 runs record `git_dirty = true`: P3 writes the chosen LRs into `configs/arms/*.yaml` just before P4 starts. Those LR lines are the only difference, and this commit records them.

---

## 2026-10-18 — Pilot chain relaunched for P4 seeds 1–4, then P1

- The user asked to continue. Free RAM was 2.1 GB of 7.6 GB, on AC power, with no Python process running.
- Relaunched `scripts/pilots.py p4 p1`, appending to `runs/logs/pilots.log`. Seed 0 is re-evaluated (~1 min); seed 1 resumes from its step-5,000 checkpoint.
- Seed 1 resumed correctly: metrics past step 5,000 were dropped on resume, and training continued from step 5,000. Seed 0's re-evaluation gave the same primary score, 0.9304.
- RAM during seed 1: the training process holds a 1.4 GB working set (3.4 GB private), leaving ~0.9 GB free. Earlier I measured ~0.9 GB before the model was built.
- **Bug fixed while P4 ran** (58084fa, test-first): `pilots.p1` treated ≥ 10 lines in the legacy `train_log.jsonl` plus `best.pt` as a finished run. The legacy `--fresh` run appends to that log, so two stopped attempts (e.g. 6 + 5 epochs) would have skipped training and scored an unfinished model. Training now counts as done only when the log holds epochs 1..10 exactly once and `best.pt` exists. A stopped attempt's log is archived as `train_log.attempt-N.jsonl` and listed in `p1_legacy_repro.json`. The running chain loaded the old `p1` at launch; that is safe for an uninterrupted first attempt, and any relaunch uses the fix. Training code is unchanged, so seeds 2–4 record a newer commit than seeds 0–1 but train identically.
- **M6 report drafted** on branch `pilot-report`, fast-forwarded into `study/m2-m6` (d0254d8). `research/PILOT_REPORT.md` covers P0, P2 and P3; P4, P1 and the G3 decision list are marked pending. `scripts/pilot_report.py` now also generates P0 and P1 tables.
- **Code review** (`/code-review medium 85f7692..pilot-report`) reported 8 findings:
  - 6 fixed test-first (47f3f17): a truncated last line of the legacy log crashed the P1 check; archive names could collide; P0 crashed without `p0_report.json`; dirty-tree P0 runs looked clean; the report crashed on a P1 artifact from the old `p1()`; the report claimed every stop costs one checkpoint, which is false for P1 (it restarts from epoch 1).
  - Partly right: the review noted that legacy `train.py` logs an epoch before saving `best.pt`, so a stop in that ~1 s window leaves an older `best.pt` behind a complete log. Its suggested fix, checking `last.pt`, doesn't close the gap, because `last.pt` is saved before the log line. Instead, `p1` now fails loudly unless the `val_loss` stored in the scored `best.pt` (recorded by `baseline_a.py`) equals the lowest logged `val_loss`. The report repeats the check, which covers the running P1 attempt that predates it.
  - Not right as stated: the review said the old `p1()` could still produce a summed-attempt log. Any relaunch loads the fixed file, so only an uninterrupted first attempt runs the old code, and that attempt writes a clean log. The report's wording was tightened anyway.
- Tests: `tests/test_pilots.py` + `tests/test_pilot_report.py`, 19 passed. The full suite waits until the chain is idle (RAM).

---

## 2026-10-18 — P4 seeds 1–2 done; fifth memory stop at ~20:00

- Seed 1 (resumed from step 5,000): primary endpoint 0.9139. Seed 2 (record: fe4633a, clean tree): 0.9263. Seed 0 re-evaluated: 0.9304, the same as before.
- **Fifth stop:** just before 20:03, Claude Code stopped the chain because system memory was critically low while the session was idle. Seed 3 had reached step 24,700 of 27,500; its checkpoint is at step 22,500, so a resume repeats ~2,200 steps (~2.5 min). Seed 4 and P1 have not started. Free RAM after the stop: 1.9 GB of 7.6 GB.
- Not restarted automatically. To resume, run `scripts/pilots.py p4 p1`; finished seeds are re-evaluated (~1 min each) and seed 3 resumes from its checkpoint.

- 20:04: the user asked to continue. Free RAM was 1.9 GB, on AC power. Relaunched `scripts/pilots.py p4 p1` in this session; seed 3 resumes from step 22,500.

---

## 2026-10-18 — P4 complete; P1 started

- P4 seeds 3 (resumed from step 22,500) and 4 finished. Seeds 0–2 were re-evaluated on relaunch and gave the same primary scores as before (0.9304, 0.9139, 0.9263).
- **P4 result** (`research/artifacts/p4_seed_variance.json`): primary endpoint mean 92.0%, seed SD 0.84 pp → **SESOI = 2.00 pp** (the floor binds; 2 × SD = 1.67 pp). OOD-longer SD 0.13 pp → **P4 gate not triggered**, but only because all seeds are at a floor (0.1–0.4%).
- Seed SD of the other endpoints, now generated in the P4 table (test-first): val 0.87, block 3.07, OOD-same 2.93, train-recall 0.23 pp. Block and OOD-same exceed the SESOI. Recorded for G3 in `PILOT_REPORT.md` §5 and limitations 6–7; no rule is changed.
- Projection with REF measured at S: **36 core runs ≈ 17.9 GPU-h**.
- SESOI entered in `decisions.md` Part C as computed, to be frozen on G3 approval.
- P1 (legacy 34M reproduction) started after P4 in the same chain. It uses the `p1()` loaded at launch, which is the post-47f3f17 code because this chain was launched after that commit.
- **P1 attempt 1 crashed at the end of legacy epoch 1** (~20:52, ~8 min in) with `UnicodeEncodeError` (cp1251). Legacy `train.py` prints a box-drawing line (U+2500) in its epoch summary. With stdout redirected to `pilots.log`, Windows encodes a child's stdio as the locale code page. The original legacy runs printed to a console, so they never hit this. The crash came before `last.pt`, `best.pt` or the first log line were written, so the attempt left no log to archive, only `tokenizer.json`, `run_record.json` and `pip_freeze.txt`, which the fresh run overwrites.
- Fixed test-first: `pilots.sh` runs children with `PYTHONIOENCODING=utf-8`. The test reproduces the crash through a child that inherits a file as stdout. Only stdio changes: legacy file I/O already passes an explicit `encoding="utf-8"`, and `PYTHONUTF8` was not used because it would change `open()` defaults. The legacy-repro code is untouched. 21 tests pass.
- **Sixth memory stop, ~21:02:** P1 attempt 2 (with the encoding fix) was stopped by Claude Code's low-memory guard at legacy step ~875 of 901 in epoch 1, before its first epoch summary. Its log and checkpoints had not been written, so nothing was archived. Free RAM after the stop: 2.3 GB. The encoding fix is covered by its test but not yet proven in a full legacy run. Not restarted automatically.
- Full suite while idle: **316 passed, 10 skipped** (71 s).
- P1 cannot resume (legacy `--fresh`; a stop loses the attempt, ~1 h 50 min of training at ~0.70 s/step). P1 is provenance only and is not an input to the G3 decision, so G3 is requested now with P1 outstanding. Recommended: run P1 from a separate terminal, where the guard does not apply.

---

## 2026-10-18 — Session paused at G3 (resume plan)

**State.** M6 is done except P1. `research/PILOT_REPORT.md` is ready for G3 (commit e170ce2 and later). **G3 is requested and not yet approved; nothing in the core grid has started.** No process is running.

**Open G3 decisions** (`PILOT_REPORT.md` §10):
1. Approve the core grid: 36 runs, ≈ 17.9 GPU-h, pre-registered order.
2. Keep C-dtok (D-006)? Recommended: keep.
3. LR grid edge: keep the pre-registered LRs. Optionally add one exploratory run (REF, LR 2.5e-4, 0.3·S, seed 0, ≈ 10 min).
4. Seeds: keep 3 per arm (stretch S2 is the remedy if contrasts end borderline).
5. Where to run: a separate terminal (recommended; the low-memory guard stopped this session six times).

On approval: mark SESOI = 2.00 pp as frozen in `decisions.md` Part C, then run.

**Time estimate** (answered for the user; AC power, uninterrupted, runs in series on one GPU):

| Stage | Runs | GPU-h | Cumulative |
|---|---:|---:|---:|
| P1 (legacy reproduction) | 1 | ~2.0 | 2.0 |
| C-tok | 6 | 3.6 | 5.6 |
| C-dec | 6 | 2.9 | 8.5 |
| C-arch | 9 | 4.0 | 12.5 |
| C-af | 3 | 1.5 | 14.0 |
| C-data | 9 | 4.5 | 18.5 |
| C-dtok | 3 | 1.4 | 19.9 |

≈ 20 h in total (expected within about ±1 h), i.e. two ~10 h overnights or one continuous stretch. On battery it would be ~6× slower.

**To resume:**
1. Plug in AC power and close memory-heavy apps.
2. P1 (not resumable; a stop restarts it from epoch 1), from a separate terminal:
   `cmd /c ".venv\Scripts\python.exe -B scripts\pilots.py p1 >> runs\logs\pilots.log 2>&1"`
   Then regenerate the tables (`scripts/pilot_report.py`) and fill `PILOT_REPORT.md` §6. Check the generated line "`best.pt` … is the best logged epoch: yes".
3. Core grid: only after an explicit G3 go. There is no core-grid orchestrator yet; `scripts/pilots.py` covers P1–P4 only, so one needs writing (test-first) for the order C-tok → C-dec → C-arch → C-af → C-data → C-dtok.

---

## 2026-10-19 — G3 approved; P1 attempt 3; core grid chained overnight; M9 analysis code

- **22:01.** On AC power, 1.8 GB of RAM free, nothing running. The user said the laptop could work until 07:00 and then went to sleep ("work freely and auto /idea-loop").
- **P1 attempt 3** was launched in a detached console (`Start-Process cmd … pilots.py p1 >> runs\logs\pilots.log`). It is not a Claude Code background task, so the low-memory guard does not apply. It passed the end of epoch 1, where attempts 1–2 died, and printed the U+2500 summary line. That shows the encoding fix (72caf6c) works in a real legacy run.
- **G3 approved** (asked once, before the user left): the recommended set. Recorded in `decisions.md` (G3 section; SESOI 2.00 pp frozen; C-dtok kept; no exploratory LR run).
- **Core-grid orchestrator** `scripts/core_grid.py` (cd957a6, test-first, 17 tests).
  - Behaviour: the 36 runs in the pre-registered order, skipping finished runs and resuming interrupted ones. A failing run is retried twice, then the grid stops.
  - `--stop-by HH:MM` starts no run whose G3-projected time (+10%) would end after HH:MM. `--dry-run` predicts the same.
  - Code review (medium): 8 findings, 4 fixed test-first. Skipped:
    - resumed runs are costed as full runs (conservative);
    - STAGES restates GRID (the grid is frozen; a test pins the counts);
    - a `sys.path` teardown nit (`pyproject` already puts `src/` on the path);
    - a dataclass-vs-dict style point.
  - Execution order within a stage (arm-major) logged as I-011.
- **Chained:** a detached PowerShell waits for P1's console to exit, then runs `core_grid.py --stop-by 07:00 >> runs\logs\core_grid.log`. Dry-run from 22:10 with the margin: C-tok, C-dec and `learned` fit before 07:00. P1 goes first (~2 h), so tonight should finish C-tok and most of C-dec.
- **Clean tree for the core runs.** Every run records `git_dirty` at its start (tracked files only). All further work (analysis code, this log) happens in the worktree `.worktrees/analysis` on branch `study/m9-analysis`, to be merged after the grid stops.
- **M9 analysis code** (f94bdf8, test-first, written before any core run finished):
  - `src/mathgen/stats/inference.py`: the hierarchical bootstrap, CMH, Holm and the §7.5 decision rule.
  - `src/mathgen/stats/contrasts.py`: C1–C12 plus the §6 exploratory contrasts.
  - `scripts/analyze.py`: writes `contrasts.json`, `results/contrasts.csv` and `analysis_tables.md`.
  - Operational choices are logged as I-012. One of them, C12's template matching, was chosen while REF's pooled P4 block numbers were known. The pooled version is reported too (`E-C12-pooled`).
- **Code review (high) of the analysis code:** 10 findings, all fixed test-first (e17f600), then tagged **`analysis-v1`**. The main ones:
  - The eval items are *crossed* with seeds, so the nested bootstrap (§7.1 read literally) understates item variance up to k-fold, and its CIs make equivalence too easy. It is now a crossed bootstrap (**DV-004, flagged for the user**). The nested CI and a crossed-bootstrap p beside the registered CMH are reported, with the verdicts they would give.
  - The PARTIAL note stated Holm backwards. Adjusted p values while tests are pending are upper bounds.
  - C12 now uses its own bootstrap p (it has a test, §7.2, but is outside the Holm family).
  - p values are bounded away from 0, and a TOST p is reported.
  - C2 is flagged when an effect goes against H1b.
  - learned − rope on OOD (exploratory) was missing and is added.
  - A run being re-evaluated now counts as pending.
- **First real output** (only REF's P4 runs exist): `analysis_tables.md` and `error_tables.md` in the worktree (generated, not committed until the grid is done).
  - **C12 = −56.2 pp** (95% CI [−58.9, −53.4]; per seed −59.4 to −53.1), p ≈ 2·10⁻⁴ → **effect, supporting H4a′**: REF's accuracy on held-out value blocks inside the trained range is far below its accuracy on unseen instances. Same verdict under both sensitivity variants. Pooled (exploratory): −52.6 pp.
  - Disclosure: the review computed C12 before rule I-012 (10) was settled. Under any reading of criterion (b), the outcome is the same.
  - Error mix (REF, 5 seeds):
    - test-ID-unseen errors are all scratchpad errors (8.0%; a wrong value in the hints, copied faithfully);
    - block: 43.9% scratchpad, 16.6% other wrong;
    - OOD-longer: 70.6% scratchpad, 7.3% format, 6.8% unparseable.
  - mat_mul (test-ID-unseen): row 1 (in the hints) 99.1% vs row 2 (not written out) 98.2% element accuracy.
- Not done tonight: figures (`scripts/figures.py`). matplotlib is not in the training venv, and installing it would change every run's recorded `pip freeze` mid-grid.
- **P1 completed** (attempt 3, 22:02–23:28): legacy val loss **0.1315** (original 0.1331); self-consistency **249/300 = 83.0%** (original 238/300 = 79.3%); generator control 300/300; `best.pt` is the best logged epoch. Baseline A is reproduced.
- **Bug: Baseline A forced-prefix scoring gave 0.0% on every template.**
  - Root cause, found statically (no second torch process while the core run trains): the forced prefix ended at `"hints": [`, but the legacy BPE learned `["` as one token, merged further with the first hint. So the forced tokens were not a prefix of the training encoding for any of the 4,861 items.
  - Ending at the space after `"hints":` is token-exact for all 4,861 items.
  - Fixed test-first (e9ea283). The scores of the unstamped first-run file are withheld in the generated pilot tables.
  - Rescoring is chained: a detached waiter runs `baseline_a.py` from the worktree after the grid exits, if that is before 06:40 (`runs/logs/baseline_a_rescore.log`).
- **Core grid started 23:28** with `bpe_num-s0`. Its record shows commit 2ebde0d, `git_dirty = false`, LR 5e-4, S = 27,500, N = 128K, deterministic mode.

---

## 2026-10-20 — C-tok: T-bpe-num complete; first confirmatory results (partial grid, before G4)

- T-bpe-num runs: primary endpoint, seeds 0–2: 98.9%, 98.3%, 98.4% (~28 min each). REF on the same seeds: 93.0%, 91.4%, 92.6%.
- `scripts/analyze.py` (stats code identical to `analysis-v1`; `git diff` empty), with 9 of 12 contrasts pending:
  - **C1 (H1a, F-int) = −14.07 pp** (per seed −14.96, −15.93, −11.30), 95% CI [−17.0, −11.0], CMH p = 2.6e-74, Holm upper bound 2.9e-73 → **effect, opposite to prediction**: T-bpe-num beats T-digit on integer templates. It is an effect under every robustness variant.
  - **C2 (H1b/H1b′) = −1.97 pp** (−1.03, −2.12, −2.75), 90% CI [−2.85, −1.13] → **inconclusive**: |Δ| is just below the SESOI and the CI is not inside ±SESOI. TOST p = 0.47.
  - Exploratory, C2 per family: F-frac −5.7 pp, F-mat −1.2, F-calc 0.0 (both arms at 100%).
  - **Negative control (expected ≈ 0): −2.86 pp**, 95% CI [−4.89, −1.13]. Per the pre-registration, a clear nonzero Δ on items whose numbers tokenize identically **points to a confound** beyond number tokenization. Flagged for G4.
- Where the gap is (seed means, test-ID-unseen): func_evaluate 72.0 vs 95.5, limit_substitution 66.7 vs 95.0, algebra_linear 91.8 vs 98.7, mat_mul 93.5 vs 100, arith_fractions 92.7 vs 98.8. Errors: REF 610 scratchpad errors vs T-bpe-num 104 (seeds pooled). T-bpe-num is also higher on block (65.1% vs 39.9%), OOD-same (24.5 vs 18.8) and OOD-longer (3.8 vs 0.2).
- **Sanity checks done** (no pipeline artifact found):
  - Inspected REF's wrong items on limit_substitution and func_evaluate against gold. They are genuine arithmetic slips in the final multi-term sum of the hints (e.g. `1·3^2 + 1·3 + 9` → 23 instead of 21), copied faithfully into the answer. The scoring is right.
  - Both arms decode and score through the same tokenizer-independent oracle. Pairing by key holds.
  - P3 had already shown T-bpe-num ahead at 0.3·S (an observation, not a test).
- **Not interpreted here (G4).** Open questions for the user:
  - Is the reversal specific to this study's small operand ranges? Most in-range numbers are a single T-bpe-num token, so the arithmetic may reduce to token-level lookups; the literature's digit advantage is mostly shown for longer operands and length generalization.
  - What drives the nonzero negative control? Candidates: vocabulary size (489 vs 873), shorter sequences, or a general training-dynamics difference.
  - Both arms sit at the lower edge of the LR grid (limitation 2).
- **01:35, oracle crash, fixed without losing the night.**
  - char-s0 trained cleanly, but its eval raised `JSONDecodeError` in `oracle._parse_int_json`: the model wrote a leading zero inside a matrix answer, which the shape regex admits but `json.loads` rejects. The orchestrator retries a failed run twice and then stops the grid, and the same eval would have crashed every time.
  - Fixed test-first and committed in the main tree (49dd9d7, clean) before attempt 2 started at ~01:36:55. Attempt 2 re-evaluated the finished model with the fixed oracle: **char-s0 primary 90.0%**. Logged as I-013.
  - No earlier score can change.
  - **Fuzz check:** 360,000 mutated or random answers over all 9 answer types, no raise. With the pre-fix parser, the same fuzzer finds 2,013 crashes in 40,000 matrix cases. Kept as a test (8ea3b5e, analysis branch).
- **C-tok complete (03:10).**
  - char seeds 0–2: 90.0%, 91.1%, 91.6% (seed mean 90.9%).
  - **C4 (H2, T-digit − T-char) = +1.45 pp** (+3.03, +0.26, +1.05), 90% CI [+0.17, +2.83] → **inconclusive**: |Δ| < SESOI, and the CI is not inside ±SESOI. TOST p = 0.24.
  - **DV-004 on real data:** for C4 the registered CMH gives p = 1.3·10⁻⁵, but the crossed-bootstrap p is 0.056 (Holm upper bound 0.5). Treating the same items in different seeds as independent pairs overstates the evidence here by orders of magnitude. The verdict is "inconclusive" either way.
  - Seed means: T-bpe-num 98.5% > T-digit 92.0% (5 seeds) ≈ T-char 90.9%.
  - Block: 65.1% / 39.4% / 34.7%. OOD-longer: 3.8% / 0.3% / 0.1%.
- C-dec started at 03:10 (dec_db-s0).
- **C-dec complete (06:06).** dec_db (D-in/B-out) seeds 0–2: 97.6%, 97.9%, 97.3%. dec_bd (B-in/D-out): 91.0%, 92.2%, 91.2%.
  - **C3 (H1c, B-in/D-out − D-in/B-out) = −6.13 pp** (−6.59, −5.73, −6.06), 95% CI [−7.17, −5.11], CMH p = 2.7e-78, crossed-bootstrap p at its bound → **effect, opposite to prediction**. It is an effect under every robustness variant.
  - The four tokenization arms line up by **output** tokenization:

    | | output digit-split | output bpe-merged |
    |---|---|---|
    | input digit-split | T-digit 92.0% | D-in/B-out 97.6% |
    | input bpe-merged | B-in/D-out 91.5% | T-bpe-num 98.5% |

  - Descriptively, the T-bpe-num advantage over T-digit sits almost entirely on the output side. That is Baeumel et al.'s locus with the opposite sign. Not interpreted further here (G4).
- **06:32: the grid stopped as designed.** `learned-s0` finished at 90.8%; `learned-s1` would have ended after 07:00. **13 of 36 core runs are done** (C-tok 6, C-dec 6, C-arch 1); 23 remain from `learned-s1`. No run was lost. The one failure (the char-s0 eval) was fixed in place.
- **06:33: Baseline A rescored** with the token-exact prefix: test-ID-unseen **84.4%**, OOD-longer **0.6%** (provenance only). The pilots are complete.
- **Wrap-up (06:35–06:45).**
  - Merged `study/m9-analysis` into `study/m7-core` (fast-forward; HEAD 3127a09 before this entry).
  - Full suite on the merged branch: **395 passed, 11 skipped** (75 s), plus `tests/test_figures.py` 5/5 in `.venv-fig`.
  - Removed the worktree's two junctions (`runs`, `data/eval`) without touching their targets (44 run entries and 5 eval files, before and after), so removing the worktree can never reach real data.
  - The pre-fix Baseline A file is kept as evidence at `runs/p1-legacy-repro-s0/baseline_a_INVALID-old-prefix_2026-10-19.json`.
  - Current outputs regenerated in the main tree and left uncommitted, because the grid is partial: `research/artifacts/{contrasts.json, analysis_tables.md, error_tables.md}`, `results/contrasts.csv`, `paper/figures/*`.

### Morning summary (2026-10-20), for the user

**Done overnight:**
- G3 recorded.
- P1 reproduced. Baseline A rescored after a bug fix: 84.4% test-ID-unseen (provenance only).
- Core-grid orchestrator built and running: 13 of 36 core runs (C-tok, C-dec, `learned-s0`).
- M9 analysis code test-first, high-effort review, frozen as `analysis-v1`. M8 error taxonomy. M9 figures. M10 paper skeleton.
- Two live bugs found and fixed test-first (the Baseline A prefix; an oracle crash). The oracle is now fuzz-tested.

**Results so far** (pre-G4; not interpreted):

| # | Δ (pp) | Verdict |
|---|---|---|
| C1 | −14.1 | **effect, opposite to prediction** |
| C2 | −2.0 | inconclusive |
| C3 | −6.1 | **effect, opposite to prediction** (output side) |
| C4 | +1.5 | inconclusive |
| C12 | −56.2 | effect, supports H4a′ |

- Negative control −2.9 pp, **not ≈ 0**: a possible confound beyond number tokenization.
- Seed means: T-bpe-num 98.5%, D-in/B-out 97.6%, T-digit 92.0%, B-in/D-out 91.5%, T-char 90.9%, learned-PE 90.8% (1 seed).

**Decisions for you:**
1. **DV-004:** the crossed bootstrap replaces the nested one as primary. It is more conservative, and the nested CI is still reported. Keep, or revert? On C4, the registered CMH gives p = 1.3·10⁻⁵ while the crossed bootstrap gives 0.056.
2. **I-012 (10):** C12's effect criterion uses its own p. Settled after C12 was computed; it changes nothing here.
3. **I-013:** the oracle reads integers in matrix, vector and roots answers with `int()`. No recorded score changes.
4. **The C1/C3 reversal and the nonzero negative control:** interpret at G4. Do you want an exploratory follow-up after the grid? It would need its own approval.

**To resume the grid** (~23 runs, ≈ 12 h including the 10% margin; AC power; from a separate console):
`cmd /c ".venv\Scripts\python.exe -B scripts\core_grid.py --stop-by 07:00 >> runs\logs\core_grid.log 2>&1"`

**Cleanup:** `git worktree remove .worktrees/analysis` is now safe (no junctions left). `.venv-fig` is gitignored.

## 2026-10-22/23 — Grid resumed: C-arch, C-af and C-data N=2K (written 2026-12-12 from `runs/logs/core_grid.log`)

This session was not logged at the time. Everything below comes from the grid log and the run directories.

- Resumed at 22:59 with 13 of 36 runs done. 14 runs finished, about 28–32 min each, no failed attempt:
  - learned seeds 1–2: 91.7%, 90.5% (seed 0 was 90.8% on 10-20).
  - none seeds 0–2: 88.9%, 88.3%, 91.6%.
  - gelu seeds 0–2: 90.3%, 89.3%, 91.3%.
  - answer_first seeds 0–2: 82.2%, 82.3%, 81.9%.
  - ref N=2,000 seeds 0–2: 41.7%, 41.7%, 41.6%.
- `ref-s0-n8000` started at 05:50 and the log ends there, with no stop message and no traceback. The cause is unknown (sleep, power or a closed console). Its checkpoint at step 15,000 survived.
- State after this session: 27 of 36 done. Left: ref N=8K and N=32K (seeds 0–2), bpe_num N=8K (seeds 0–2).

## 2026-12-11/12 — Core grid complete (36/36); all twelve contrasts computed (before G4)

- Relaunched 2026-12-11 21:22 from a detached console: `core_grid.py --stop-by 09:00`, AC power, Chrome closed for RAM.
- **Provenance:** all nine runs record commit a2cea8b, `git_dirty: False`, torch 2.11.0+cu128 on the RTX 3050 Laptop GPU.
- `ref-s0-n8000` **resumed from its step-15,000 checkpoint** (`train_stats.json`: `resumed_from_step: 15000`; 822 s this session, 1,777 s in total). Its score sits with the uninterrupted seeds (60.4% vs 60.4% and 58.6%). Flag for G4 as the only resumed run in the grid.
- Results, all first attempts, no traceback:
  - ref N=8K: 60.4%, 60.4%, 58.6%.
  - ref N=32K: 79.3%, 83.6%, 81.8%.
  - bpe_num N=8K: 53.9%, 54.4%, 54.9%.
- **01:51: core grid complete.**
- Regenerated in the main tree and left uncommitted:
  - `scripts/analyze.py` → `research/artifacts/{contrasts.json, analysis_tables.md}` and `results/contrasts.csv`.
  - `scripts/error_analysis.py` → `error_tables.md`.
  - `scripts/figures.py` (`.venv-fig`) → `paper/figures/*`, 7 figures, png + svg.
  - The 27-run versions are backed up outside the repo.
- C1–C4 and C12 are unchanged from 10-20. The newly computed contrasts (Holm over C1–C11):

  | # | contrast | Δ (pp) [per seed] | 90% CI | verdict |
  |---|---|---|---|---|
  | C5 | rope − learned | +1.37 [+2.28, −0.34, +2.17] | [+0.00, +2.69] | inconclusive |
  | C6 | rope − none | +2.78 [+4.19, +3.11, +1.05] | [+1.30, +4.25] | effect (as predicted) |
  | C7 | none − rope, OOD-longer | +1.13 [+0.69, +1.78, +0.91] | [+0.59, +1.74] | inconclusive |
  | C8 | swiglu − gelu | +2.06 [+2.73, +2.10, +1.35] | [+1.14, +2.97] | effect |
  | C9 | hints-first − answer-first | +10.23 [+10.89, +9.09, +10.70] | [+8.94, +11.46] | effect (as predicted) |
  | C10 | memorization gap, N=2K minus N=128K | +50.96 | [+49.34, +52.55] | effect (as predicted) |
  | C11 | (T-digit − T-bpe-num) at 8K minus at 128K | +11.54 [+12.31, +12.91, +9.39] | [+9.58, +13.37] | effect |

- Every verdict is the same under the DV-004 variants: crossed-bootstrap p, and the nested CI.
- **For G4 (descriptive, not interpreted):**
  - **C11 is a sign flip with N.** At N=8K, T-digit leads T-bpe-num by about +5.4 pp (59.8% vs 54.4%). At N=128K it trails by about −6.1 pp (92.4% vs 98.5%, seeds 0–2). This bears directly on the C1 reversal question from 10-20.
  - **C8's Δ (+2.06) is only just above the SESOI (2.00).** TOST p = 0.54.
  - **C9's gap is larger on templates with ≥ 2 hint steps:** +13.7 vs +7.7 pp, exploratory.
  - **The H5 learning curve (REF)** goes 41.7 → 59.8 → 81.6 → 92.4%. The gain per doubling of N is +9.0, +10.9 and +5.4 pp.
- Nothing committed or pushed. `study/m7-core` is still local only (GitHub has `main` and `legacy-repro`).

# FQML-NIDS — Team context (read this first)

**Last updated:** Thu 3 Dec 2026 · **Status covered up to:** Thu 3 Dec 2026, 22:00 (E0 report skeleton in PR #73; E0 protocol A grid running on the workstation from `~/FQML-NIDS-grid`, `main` acf7673; DATA-6 on `main` via #65, INTERFACES 2.5.0; E0 fold 0 first pass on DATA-6 done, internal; `Tot sum` shortcut check done: `Tot sum` and `Rate` kept and named as a limitation (D9), protocol B sensitivity check proposed in PREREG_E0 §7 (needs all four); D9 rule, D11 part 2, D13, E5 fixes in the "Phase 1 review fixes" PR)
**Rule:** this file is the single source of truth for project status. Whoever finishes a work session that changes status, a decision or a deadline updates it in the same pull request (see "How to keep this file current" at the end). Details live in the files linked from each section.

---

## 1. The project in one paragraph

FQML-NIDS is an E-JUST graduation project (Sep 2026 – Jun 2027): a **leakage-aware benchmark** testing whether a small quantum model (a variational quantum circuit, VQC) adds anything to **federated network intrusion detection**, plus tests of privacy (DP-SGD, membership inference, quantum shot noise vs DP noise), robustness to attacks on federated learning, and a post-quantum secure channel. Training is simulated; real quantum hardware (IBM Heron, Quantum Inspire Tuna-17) is used only for inference later. **We claim no quantum advantage.** If the VQC loses to classical models of the same size, that is a valid result and the fair, leakage-free test setup is the contribution.

**Phase 1 question:** on CICIoT2023, tested without leakage, does the VQC beat classical models of the same size, and how far is it from the best classical models?

## 2. Team and areas

| Member | Area | Owns |
|---|---|---|
| **Nouran** | AI and quantum ML (lead) | Quantum and classical models, training, tuning, DP-SGD, privacy pilot, EXP-1, E0 report. Only member with AI/QML background. |
| **Ganna** | Attack data | Datasets, cleaning, splits/folds, data quality and leakage checks, CICIoMT2024, CICIDS2017 |
| **Kareem** | Attacks and defences | Threat model, attacks on federated learning, defences, privacy attacks, client partitions, federated trial run |
| **Sheghaf** | Crypto and infrastructure | Post-quantum crypto, experiment runner, metrics module, results saving, tables/charts, IBM jobs |

`docs/INTERFACES.md` section owners: 1 data Ganna · 2 models Nouran · 3 federated Kareem · 4 privacy Nouran, post-quantum Sheghaf · 5 results logging Sheghaf.

**Working rules**
- Every pull request gets one reviewer from a **different area**. Nobody approves or merges their own PR. Changes to another area's code also need that owner's approval.
- When one area depends on another, the providing area writes a short spec first (`docs/specs/`).
- Interface changes go in one PR titled "Interface change: …" with a version bump of `INTERFACES.md`, approved by all four.
- Everything runs in Docker: `docker compose -f docker/compose.yml exec dev <command>` from the repo root. MLflow UI on port 5001.
- New libraries: add to `requirements.txt` in a PR; never hand-edit `requirements/lock.txt`.
- Never commit tokens or keys (env vars / Colab Secrets only).
- A design change is adopted only if a checked fact shows it raises the value of the results; time and compute cost are not reasons to reject it.
- Thursday sync (30 min) every week; the Scribe updates `docs/DECISIONS.md`, the Integrator keeps `main` green.
- Each member writes the thesis chapter for their own area.

## 3. Where things are

- **Repo:** `github.com/Nouran24625/FQML-NIDS` — **publicly readable as of 24 Nov** (anonymous clone works); change under Settings → General if it should be private. CI = GitHub Actions (Docker build, pytest, PQ smoke test).
- **Decisions log:** `docs/DECISIONS.md` (every D-number below is explained there).
- **Interfaces:** `docs/INTERFACES.md` 2.4.0 (2.2.0 and 2.3.0 federated section 3, Kareem; 2.4.0 finite-shot mode of `TorchVQC`, Q-1).
- **Datasets list:** `docs/DATASETS.md`. **Specs:** `docs/specs/` (EVAL-1, H-10, DATA-6, EVAL-2). **Pre-registration:** `docs/PREREG_E0.md` (final, 24 Nov), `docs/PREREG_MIA.md`. **Notes:** `docs/notes/Q1b_shot_noise_vs_dp.md`. **Thesis outlines:** `docs/thesis/`. **Team notebook:** `notebooks/LEARN-1_E0_ideas.ipynb` (everyone runs it and answers its 5 questions).
- **Cleaned data:** `data/interim/ciciot2023_v1/ciciot2023_clean_v1.parquet` (1.5 GB, not in git). Shared copy on Drive: `FQML-NIDS-data/2023 cleaned + readme/` (checksum in `data/checksums.json`, verified 20 Nov). Report: `results/data_reports/ciciot2023_clean_v1.json`.
- **Folds:** `data/folds/ciciot2023_A.json`, `data/folds/ciciot2023_B.json`.
- **University workstation (CSIT compute pool, set up 24 Nov by Kareem):** the team's workstation account, login node csit-csc, work through Slurm (`-p cpu`). The account has no Docker access, so the same `docker/Dockerfile` is built with rootless Podman (storage on local disk via `~/.config/containers/storage.conf`) and converted to `/pool/scratch/$USER/images/fqml-nids-dev.sif`; `~/bin/fqml <command>` runs a command in it with the repo at `/workspace`, and `~/FQML-NIDS/runs/job-template.sh` is a Slurm template. Repo at `~/FQML-NIDS` for Kareem's federated grid (do not pull or reset it while that runs); **the E0 grid runs from its own clone `~/FQML-NIDS-grid`** (3 Dec, below) (update with `git pull`; rebuild the image only when `requirements/` or the Dockerfile change). Checked on main d2f6073 (25 Nov): 364 tests pass, 2 skipped, and `pip freeze` is identical to the laptop image. Same-seed A8 run vs a laptop (Docker): every score identical once the MLP twin is seeded (fix in `demo/a8_vqc_train.py`); one run is no faster on the workstation (159 s vs 141 s). **Fast path:** a run of this size gains nothing from 2–8 threads (300 steps: 19.2 s at 1 thread, 24.1 s at 8) and peaks at ~1.4 GB, and the binding cap is the `student` QOS: 16 CPU threads and 1 GPU per user at a time (2 days per job), with at least 2 threads per task, so experiments go out as job arrays of 1-core, 2 GB tasks (`runs/array-template.sh`, at most 8 at once). Measured: 15 full A8 runs finished in 621 s as one array running 4 at a time (an interactive shell held the other 8 threads), against ~40 min one after another on the laptop. The cleaned parquet is at `~/FQML-NIDS/data/interim/ciciot2023_v1/` (SHA-256 matches `data/checksums.json`, 24 Nov) with the fold manifests in `data/folds/`. **Speed test (24 Nov):** `/pool` storage writes ~10 MB/s and reads ~14–28 MB/s (the parquet takes ~110 s to read), node-local disk 2–3 GB/s (1.4 s), so `fqml` keeps a checked copy of the parquet on each node's local disk (`/var/tmp/$USER/data`, staged on all four nodes) and binds it at the usual path; internet on the login node 28–40 MB/s down, ~7 MB/s up, but downloads from GPU nodes crawl (~0.1 MB/s), so fetch packages on the login node. CPU: 170 GFLOP/s on 1 thread, 620 on 8. **GPU test (A8 script, same seed, Quadro RTX 5000, torch 2.14.1+cu130 swapped into the team image for the test only):** batch 256, VQC 81 s on GPU vs 113 s on 1 CPU thread; batch 4096, VQC 82 s on GPU vs 866 s on 4 CPU threads (10.5×); same scores on GPU and CPU; the small MLP is slower on GPU. CUDA wheels for that test are kept in `/pool/scratch/$USER/wheels/cu130`. The frozen image stays CPU PyTorch (D5); a CUDA image would be a requirements PR.
- **Plans:** "FQML-NIDS Phase 1 Plan v3 — Whole Team" and the four personal v3 plans (Nouran, Ganna, Kareem, Sheghaf). Older v1/v2 plans are kept for history only.
- **Longer records** (in the `claude/` notes): Design changes 16 Nov · Phase 0 amendments 16 Nov · Checkpoint 1 results 18 Nov (corrected 24 Nov) · Phase 1 plan v3 (18 Nov) · Q-1 results 21 Nov · GitHub status and branch fix 24 Nov · Phase headers (whole-project roadmap).

## 4. Where we are (as of Sun 29 Nov)

**Phase 0: closed.** Docker/CI/MLflow, PyTorch VQC simulator, batched FedAvg (matches sequential on real data 8/8), per-sample gradients, circuit v2 (0 dead parameters), CNOT chain mapping to IBM Heron and Tuna-17 with 0 extra gates. Phase 0 amendments merged as PR #16 (17 Nov).

**Phase 1: running Thu 19 Nov → Gate 1 Fri 18 Dec 2026** (spare days 21–24 Dec). SYNC-1 (19 Nov) accepted D8, D8a, D9, D11 part 1 and D17 (all four). Integrator and Scribe for this month: not recorded yet — whoever knows, add them here.

**Branches (25 Nov): everything is on `main`.** #19, #38, #39, #41 and #21 brought the Checkpoint 1 chain, the rescued federated work (#27, #28, #32, #34) and Q-1 to `main`; #43–#49 and #51 followed on 25–26 Nov and #52 (EVAL-1) on 28 Nov; old branches are being deleted. #53 (federated grid with the VQC runs, Kareem), #54 (H-10) and #55 (EXP-0, EVAL-3) merged on 29 Nov. #54 and #55 were merged by their author; Nouran reviewed them after the merge (`docs/notes/review_H-10_EXP-0_2026-11-29.md`). #56 (E0 on the workstation, Nouran) merged on 30 Nov. Open: #57 federated final runner (Kareem, reviewer Sheghaf); `eval/stats` (EVAL-2, Sheghaf), no PR yet. A commit pushed to a branch whose PR was already merged does not reach `main` (it happened again on 25 Nov with #43 → #46): check `gh pr view <n> --json state` before pushing more to a branch. **Rules from the 24 Nov clean-up:** every new PR targets `main`; before clicking Merge, check that the PR's base branch is not already merged (if it is, change the base first); merge with "Create a merge commit", never squash or rebase; after a merge that changes `requirements/lock.txt`, everyone rebuilds Docker and runs the tests (H-3).

**Done:**
- Data: DATA-2 cleaner v1 (D8), DATA-3 folds A and B (D8a), DATA-5 Checkpoint 1, DATA-4 quality report + DATA-1b (Ganna, #33), the `Number` check (24 Nov).
- Infrastructure (Sheghaf): EVAL-1 shared metrics module `fqml/eval/metrics.py` with tests (#52, 28 Nov); the federated loop calls it automatically (`fqml.fl.batched.evaluate`). H-10 training loop `fqml.train.loop.fit` with validation, early stopping and best weights (#54, 29 Nov). EXP-0 runner `python -m fqml.exp.e0` and EVAL-3 result files `fqml/exp/results.py` (#55, 29 Nov): one command per run, tuning on seed 0 of each protocol A fold, protocol B from the A majority, thresholds from validation, test scored once, 1,024-shot scores for every VQC; until DATA-6 is in, it uses a labelled stand-in and writes to `results/e0_standin/` only.
- E0 on the workstation (Nouran, 29 Nov): `scripts/workstation/make_e0_tasks.sh` lists the 765 E0 runs that are ready (seed 0 of A tunes first, then seeds 1–2 and side checks, then protocol B), `e0_grid.sbatch` runs them as a Slurm array.
- Models and privacy (Nouran): Q-1 finite shots (#21, INTERFACES 2.4.0) and its batch-256 re-run; Q-2; EXP-1 final pre-registration (#20); D11 part 2 with committed tuning trials (#22); DATA-6 spec and EVAL-2 spec, Q-1b note, LEARN-1 notebook (#36); Q-3 RFF model, CLS-1 model factory, PRIV-2 DP-SGD (#37); PRIV-3 checks 1–3 (#39: Opacus equivalence and per-sample gradients in CI, one-run canary audit; real-data run `python -m experiments.priv3_checks`); WRITE outline of the AI/QML chapter (#40).
- Federated and security (Kareem): H-8 scope (#26), SEC-1 + FED-2 (#24), FED-1/3/7 (#25, INTERFACES 2.2.0), FED-4, FED-5 (D12), FED-6 (INTERFACES 2.3.0) and the attack grid (rescued via #38, on `main` since #41), PRIV-5 (#29), ABS-1 (#30), attacks chapter outline (#31); H-3 passed (358 tests, PQ smoke, 25 Nov); federated runs without `Number` (#43); protocol B and every federated model from the E0 factory (#43, #46); DATA-6 switch, `--lr`, Slurm grid scripts, PRIV-5 federated canary audit (#48); university workstation set up (#47); PREREG_MIA amended to the PRIV-3 audit (#45); live demo with RFF and 1,024-shot VQC scoring (#44); chapter sections 1–4 drafted (#49); federated grid over 5 folds and 3 seeds, plus the VQC at lr 0.003 over 5 folds under protocols A and B, and EVAL-1 scores in every arm of FED-4 (#53); attack grid under protocol B, 5 folds × 3 seeds (#53); **federated final runner** `experiments/fed_final.py` (#57, open): FedAvg, local-only, centralised and centralised with FedAvg's optimizer schedule, on EXP-0's rows and inputs, thresholds from validation, the test block scored once with EVAL-1, E0 result files; its stand-in grid (`vqc` vs `mlp_p64`, 3 splits, A and B, 5 folds × 3 seeds, 180 runs) is running on the workstation.
- Team: CONTEXT.md and CLAUDE.md (#23); H-1, H-2.

**E0 fold 0 on DATA-6 (3 Dec, internal):** the 27 seed-0 tuning runs of protocol A fold 0 (core, ladder, reference) finished on the workstation (Slurm jobs 639–641, all exit 0, no memory kills; RF at 50,000 rows peaked at 22.6 GiB of 32G) at commit 903cc56, the head of #65, in `results/e0_preliminary/` (not committed); copied unchanged (runs and tuning files, same code) into `~/FQML-NIDS-grid/results/e0` on 3 Dec as the grid's fold 0 seed 0. Two points before other folds run: RF `all` at 50,000 gets 0.000 detection at 0.1% FPR because its 0.1% threshold is exactly 1.0 (ties at the top score; alarm is `score > threshold`); `mlp_p128` comes out at the same 127 parameters as `mlp_p120` (width 7).

**E0 report skeleton (3 Dec, Nouran):** `docs/reports/E0_report.md` on branch `docs/e0-report-skeleton` (PR #73): every number is a placeholder filled by `scripts/make_e0_tables.py`; nothing from the fold 0 first pass. Proposed with it (Nouran, 3 Dec; for team approval by Ganna, Kareem and Sheghaf at PR review): protocol C runs only if CICIoMT2024 is ready by Fri 11 Dec (classes matched, features checked, protocol A models scored), otherwise C moves to Phase 2 (PREREG_E0 §7 row of 3 Dec). Below the smallest ladder rung the size now reads "below mlp_p64 (59 parameters)" (`fqml/eval/stats.py`, PREREG_E0 §7 row of 3 Dec, wording only). Not generated by the table script yet: per-attack-type detection (in the run JSON, not in `results_log.csv`), protocol C, and a narrow all / no-twin / conflict = 0 table.

**`Tot sum` shortcut check (3 Dec):** the D9 shortcut rule and its thresholds were pushed (f4e81ed, f9e256d) before the results were read. Fold 0, validation blocks, XGBoost N = 5,000 (job 684, `main` 948804e): single-feature separation of the 100- vs 10-packet windows `Tot sum` 0.756–0.840, `Rate` 0.811–0.861 (threshold 0.90; `Number` 0.999); without `Tot sum`, protocol A 8-class macro-F1 falls 0.070–0.078 (limit 0.03), and protocol B unseen-type detection at 1% FPR falls 0.188 with top 8 (0.974 → 0.787) and 0.005 with all features. Without both, top-8 protocol B detection falls to 0.492. Neither part of the rule holds for either feature. Decided (Nouran, 3 Dec, recorded in D9): `Tot sum` and `Rate` are kept and named as a limitation in the E0 report with these numbers. **Proposed for approval by all four (PREREG_E0 §7, 3 Dec, before any protocol B E0 run):** a protocol B sensitivity check, the six core models on a top 8 re-chosen without `Tot sum` and `Rate`, 5 folds × 3 seeds, reported beside the main protocol B results; about 50 h of run time (7–9 h on the workstation at 8 at a time); needs an `--exclude` option in the E0 runner. PREREG_MIA §5 now names the `make_canaries` rows option.

**DATA-6 (3 Dec):** on `main` since #65 (merged as-is, reviewer Ganna); built from the spec: `fqml/data/preprocess.py`, `tests/test_preprocess.py` (447 tests pass on the workstation, job 632), INTERFACES 1.3 → 2.5.0, settings for protocol A and B folds 0–4 in `results/preprocess/` (fitted at commit da22d78, job 636). Choices made where the spec was open (Nouran, 2 Dec): Spearman ρ on the clipped values; a skip records the chosen feature with the highest |ρ|; "binary" = only 0 and 1. The E0 runner reads the files (`auto` → DATA-6, checked on 5,000 real test rows, A and B fold 0). Top 8 differs between folds: Tot sum, AVG, Header_Length, ack_count, Rate and TCP in most; `Max` is skipped at ρ 0.9504 with AVG in A fold 0 only and chosen in every other fold; `Tot size` (ρ 1.000 with AVG) is skipped in all 10. The CICIoT2023 flag columns are fractions, not 0/1, so they get log1p under the spec rule.

**Not on GitHub yet (3 Dec), all past due:** DATA-8a, D16 and IAT-DOC (Ganna, Fri 27); D14 (Sheghaf, 23 Nov). DATA-6 is on `main` (#65), so the real E0 runs, Q-1b on real rows, the PRIV-3 real-data run and Kareem's FED-1/FED-4 finals (re-run on DATA-6 with one command) are no longer blocked by it. SYNC-2 (Thu 26): no outcome recorded; the five pending approvals are listed under "Pending decisions" in `docs/DECISIONS.md`.

## 5. Key results so far

**Checkpoint 1 (XGBoost, validation blocks, 18 Nov; corrected 24 Nov):**
- Random row split inflates 8-class macro-F1 by ~5 points (0.628 → 0.575 under protocol A). Gap of 100 rows is enough. Dropping IAT costs nothing.
- Binary F1 (~0.995) hides a 33–52% benign false-alarm rate at the default threshold; at a fixed 1% false-alarm rate, 98.3% of attacks are caught. → Binary is judged by recall at fixed FPR, never by F1.
- **`Number` is the packet-window size (DATA-4) and was a shortcut.** Without it (24 Nov, `sqrt`, fold 0): protocol A barely changes (8-class 0.607 → 0.587; recall at 0.1% FPR 0.979 → 0.952), but **under protocol B unseen attacks caught at 1% FPR fall from 98.0% to 51.9%** (ROC-AUC 0.994 → 0.946). The old "unseen attacks detected as well as seen ones (98.7%)" was mostly the shortcut. Family assignment of unseen types is unchanged (60% 8-class, 98% 7-class: errors are DDoS vs DoS).
- What fails: same-protocol floods (DDoS vs DoS vs Mirai) and low-volume families (SQL injection, brute force, Web, benign vs Recon).
- DATA-4: identical rows with different labels cap any model at 0.955 8-class / 0.997 7-class macro-F1; 67–73% of protocol A test rows have an exact twin in training.

**Federated (FED-2/4/6; 5 folds × 3 seeds; stand-in features, `Number` excluded, validation block; `results/FED_FIRST_PASS.md` §0–0d, #53 and #57):**
- Robust aggregation stops Web suppression on IID sites in 15/15 runs (Web recall: FedAvg 0.12, median 0.39, trimmed mean 0.29) and fails on the sites split (0.07 / 0.10 / 0.08), where each site holds different attack types.
- Median costs detection with no attacker on whole-family sites (lower than FedAvg in 21/30 runs), none on IID sites (0/30).
- Protocol A: federation names the family of attack types a site never held in 5/5 folds (3,000-parameter MLP 0.53 against 0.35 alone; whole-family sites 0.38 against 0.00); detection is the same federated or alone. Protocol B (types no site held): the family gain is small and inconsistent (0.45 against 0.39, 4/5 folds).
- **Protocol B attack grid (§0c, 15 runs):** suppressing the Web types the sites hold also hides a Web type no site trained on (FedAvg, unseen-Web recall 0.56 → 0.31 on IID sites, 0.51 → 0.20 on sites); median and trimmed mean restore it on IID sites (14/15, 15/15) and fail on sites (0.22, 0.25). Mirai suppression on whole-family sites: 0.59 → 0.26, not restored by either rule.
- **VQC (64 parameters) against the matched 59-parameter MLP, lr 0.003, 5 folds × 3 seeds, protocols A and B (§0b):** the protocol B collapse at lr 0.01 is gone (centralised 0.12 → 0.42 ± 0.12 caught at 1% FPR), so its learning rate must be tuned (D11 part 2). Macro-F1 equals the MLP's (within 0.04); detection at 1% FPR is lower in every setting (centralised 0.59 vs 0.66 protocol A, 0.42 vs 0.54 protocol B). Federation helps it name never-held types as it does the MLP (sites 0.54 vs 0.28 alone, 15/15 runs). FedAvg of the VQC is unstable on whole-family sites (5 of 15 runs fall to 0.23–0.38 detected; the MLP holds 0.65 in every run). No quantum advantage on any measure.
- **FedAvg's optimizer, not the federation, made the IID gap on EXP-0's inputs (§0d):** FedAvg 0.43, centralised 0.51, centralised with a fresh Adam every round 0.44 (protocol A fold 0, `mlp_p64`). The final runner therefore has a fourth arm (`central_reset`) so FED-4 separates the cost of resetting Adam from the cost of not pooling rows.
- The same run and seed differ by up to 0.06 macro-F1 between laptop and workstation (3,000-parameter MLP): only means over folds and seeds are claims.

**Q-1 (shots, 21 and 24 Nov):** at batch 64 a shot-trained step costs the same as exact on a T4; at batch 256 (the E0 batch) about 3×. Gradient RMS error at 1,024 shots: ~16–21% for `vqc`. Shot noise vs DP noise: equal at S* = κB/(σ²C²) (κ = 1.31 `vqc`, 0.75 `vqc_lin`, 0.66 `vqc_noent`); at B = 256, C = 1, σ = 1 and 1,024 shots, DP noise dominates (shot noise adds ~15% to the noise std for `vqc`). Gradient norms are from synthetic inputs; re-measure after DATA-6.

## 6. Design decisions in force

- **Datasets:** CICIoT2023 → CICIoMT2024 (second campaign, enables protocol C and a two-site federation) → CICIDS2017 (best effort). Edge-IIoTset and UNSW-NB15 fingerprinted, unused.
- **Evaluation protocols:** **A** time-blocked 5 folds inside each attack type, gap 100 · **B** unseen attack type within a family · **C** train CICIoT2023, test CICIoMT2024 shared classes (to build, DATA-8b). Random split (R) only as a leakage reference.
- **Runs:** 5 folds × 3 seeds, paired comparison with the fold as the unit. Run ID `E{n}-{dataset}-{model}-{variant}-{protocol}-f{fold}-s{seed}` (`fqml.utils.run_id`).
- **Features:** IAT never a model input (D9, accepted); `Number` dropped too (D9 addition, proposed 24 Nov with the measurement above; awaiting approval, see the 3 Dec sync below) → 35 features. Per-fold preprocessing to [0, π], top 8 by mutual information with a redundancy rule (DATA-6 spec). Duplicates marked with `dup_group`, not deleted; scores also reported on test rows with no exact twin in training.
- **Training sample and tuning:** per-attack-type sample spread over time, class weights ∝ 1/√(family count) (D11 part 1). N = 5,000 rows per type for every compared model; reference models also at 50,000. 12 pre-committed trials per model per fold (`configs/tuning/`), early stopping (patience 10), batch 256, VQC depth 3 (D11 part 2). Only 8-class models are trained; 7-class and binary come from their predictions.
- **Metrics:** 8-class and 7-class (`c7m`, DDoS+DoS merged, computed from 8-class predictions) macro-F1; binary = attack recall at 0.1% and 1% FPR + ROC-AUC; per-attack-type scores averaged over types (D17).
- **Models:** `vqc` (CNOT chain + local readout, 64 parameters, main model) · `vqc_lin` (chain + linear readout, 120) · `vqc_noent` (no CNOTs + linear readout, 120). Six pre-registered comparisons: `vqc` vs `mlp_p64` and vs RFF, `vqc_lin` vs `vqc_noent`, each on 8 and 7 classes; corrected paired t-test over folds, Holm correction (PREREG_E0). Classical: LR, MLP size ladder (64, 120, 128, 256, 512, 1k, 3k), MLP-large, XGBoost, RF, RFF. All built by name with `fqml.models.classical.build`.
- **Shots (E5, proposed, Sheghaf to confirm):** E0 trains VQCs exactly; every VQC also scored with 1,024 shots at test time; shot-trained subset `vqc` + `vqc_lin`, protocol A, 5 folds (~5 GPU-hours).
- **Federation:** batched FedAvg loop for experiments (D3) with local-only (FED-7), sites and whole-family partitions (FED-3), robust aggregators and the attack hook (FED-6), inputs from DATA-6 as soon as it is on `main`; the federated grid runs on the workstation (`scripts/workstation/`). Flower only for the PQC benchmark and demo.
- **Privacy (D13, proposed):** Phase 1 runs are centralised, so the privacy unit is one row and every ε is example-level; device or site level comes with federated DP. δ = 1e-6, Poisson sampling, B = 256, Opacus RDP accountant (+ PRV cross-check), C = 1.0 fixed, ε ∈ {∞, 8, 4, 1}. DP-SGD code: `fqml/privacy/dpsgd.py`; checks: equal to Opacus, per-sample gradients, one-run canary audit (`fqml/privacy/audit.py`).
- **Post-quantum channel:** X25519 + ML-KEM-768 key exchange, ML-DSA-65 model signing.
- **Claims:** no "first"; no "post-quantum secured federation" unless built and measured; no quantum advantage claim.
- **Not in Phase 1:** federated E1, attack/defence experiments, full privacy study, noisy simulation and hardware runs, QCNN, secure aggregation, compression, PQC benchmark E7, dashboard, EVE-NG demo.

## 7. Next deadlines (Gate 1 critical chain in bold)

| Date | What | Owner |
|---|---|---|
| **Now** | **H-3: everyone rebuilds Docker from `main` and runs the tests**, including `tests/test_train_loop.py` and `tests/test_e0_runner.py` (new on 29 Nov); delete merged branches | All |
| **Now** | Review #57 (federated final runner) | Sheghaf |
| **Now** | **E0 protocol A grid (started 3 Dec, 21:55)** from the clone `~/FQML-NIDS-grid` at `main` acf7673 (not `~/FQML-NIDS`). #67 reached `main` (469f7dd) minutes after the start; it changes only `fqml/privacy/audit.py`, tests and docs, none of which E0 imports, so the grid stays at acf7673 and every run records the same commit. Data and the 19 fold 0 model files hard-linked from `~/FQML-NIDS-data6` (the copied run files point at `runs/e0/models`), so the clone does not depend on data6; results in `~/FQML-NIDS-grid/results/e0`. Slurm: 953 cache warm-up (done), 954 and 964 normal runs (%8, 6G: peak 4.9 GiB in job 639), 955 and 965 XGBoost at 50,000 (16G, %2), 956 and 966 RF at 50,000 (%2, 28G: peak 22.6 GiB in job 640); an out-of-memory run is re-run once at the old value (8G, 32G) and listed in `results/e0_oom.txt`; `results/e0_stage_loop.sh` re-runs `make_e0_tasks.sh` every 10 min and submits each next stage (job IDs in `results/e0_jobs.txt`). 435 protocol A runs (27 done). PRIV-4 array 894 lowered to %2 (3 Dec, 22:10), so E0 has 12 of the 16 QOS CPUs until 894 ends (about Fri 4 Dec evening; at worst Mon 7 Dec), then 16. Expected end of protocol A: Sun 6 Dec midday to Mon 7 Dec morning (about 60–82 h from the start). The account's 64G memory cap also binds: RF and XGBoost at 50,000 rows run together only when few normal runs are up. Protocol B after it | Nouran |
| Wed 25 Nov | E5 confirmed | Sheghaf (with Nouran) |
| Thu 26 Nov | SYNC-2: no outcome recorded anywhere (repo, GitHub, Drive, checked 29 Nov). Whoever took notes writes them into `docs/DECISIONS.md` and here | All |
| **Thu 3 Dec** | **Sync: approve the D9 addition (`Number`), D11 part 2, D13 (with Kareem's review), E5, D12; record Integrator and Scribe** (unless SYNC-2's outcomes are recorded first) | All |
| **Now** | **DATA-6: review and merge** branch `data6/preprocess` (built 3 Dec) | Ganna (review), Nouran (PR) |
| Fri 27 Nov | DATA-8a (CICIoMT2024 fingerprint); IAT-DOC | Ganna |
| Fri 27 Nov | D14 (overdue); PR for `eval/stats` (EVAL-2) | Sheghaf |
| Fri 27 Nov | D16 (do CICIoMT2024 columns match?) | Ganna |
| Fri 27 Nov | LEARN-1 notebook run, 5 questions answered | Ganna, Kareem, Sheghaf |
| After DATA-6 | Q-1b re-measured on real rows; PRIV-3 real-data script (`python -m experiments.priv3_checks`) | Nouran |
| Fri 4 Dec | **CLS-2 and Q-4 tuning** (stage 1 of `make_e0_tasks.sh`, needs DATA-6); first-pass check (stand-in, now) | Nouran |
| Fri 4 Dec | EVAL-2 statistics module (from the spec) | Sheghaf |
| 7–9 Dec | **E0 under protocol A**; PRIV-4 privacy pilot (Wed 9) | All / Nouran |
| 10–11 Dec | **E0 under protocol B** | All |
| Fri 11 Dec | CICIoMT2024 ready for protocol C (D16, DATA-9, models scored), or C moves to Phase 2 | Ganna (data), Nouran (runs) |
| Thu 17 Dec | Gate 1 dry run | All |
| Fri 18 Dec | **Gate 1; E0 report** (Nouran); D10 | All |

**Gate 1 must-pass (status 29 Nov):** 1 fold manifests — accepted, on `data/checkpoint1` · 2 quality report — done (DATA-4) · 3 Checkpoint 1 — done, D9 and D17 accepted (`Number` addition pending) · 4 CICIoMT2024 — open · 5 E0 protocol A — open (needs runner) · 6 E0 protocol B — open · 7 metrics module and runner — done (#52, #54, #55; tests to be run in H-3) · 8 DP-SGD checks — code and tests done (check 2 in CI); real-data run after DATA-6.

## 8. How to keep this file current

After any session that changes status, a decision or a date:
1. Edit the relevant section (don't append a diary — replace the old status).
2. Bump "Last updated" and "Status covered up to" at the top.
3. Commit it in the same PR as the work, or as a small PR titled "Context update: …".

If you used Claude for the session, ask it at the end: *"Update CONTEXT.md with what changed in this session"* and paste the result.

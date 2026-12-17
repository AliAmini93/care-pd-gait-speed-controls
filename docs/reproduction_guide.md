# Reproduction guide and manuscript-table mapping

This guide gives the reader-facing run order, prerequisites, external-file contracts and exact local output paths for the numerical results reported in the manuscript.

**No data, weights or numerical study outcomes are bundled in this repository.** None of the portable commands below has been run on the real CARE-PD files in this layout, so real-data portable equivalence remains unverified. Nothing here supports clinical use, grants rights to third-party material, or constitutes a disclosure review.

---

## 1. Prerequisites and hardware

Use Python 3.11 (tested with 3.11.15) and the pinned packages in [requirements.txt](../requirements.txt):

| Package | Pinned version | Required by |
|---|---|---|
| `numpy` | `1.26.4` | All analyses (`run_p1.py` enforces exact match) |
| `scipy` | `1.16.0` | All analyses (`run_p1.py` enforces exact match) |
| `scikit-learn` | `1.6.1` | All analyses (`run_p1.py` enforces exact match) |
| `torch` | `2.9.1` | `r8d`, `representation`, `run_sequence.py`, `run_tuning.py`, `run_provenance.py` encoder probe (original GPU runs used `2.9.1+cu128`) |
| `einops` | `0.8.1` | `run_provenance.py` MoMask encoder probe |

### What runs where

| Scope | Device | Third-party files needed | User adapter module needed |
|---|---|---|---|
| Synthetic tests (`tests/run_all.py`) | CPU | None | None |
| `run_p0.py`, `run_p1.py`, `run_followup.py r1c/r8a/r8b/r8c/abcd*` | CPU | CARE-PD canonical pickles | None |
| `run_benchmark.py`, `run_table_completion.py`, `run_ordinal.py` | CPU (no `torch`) | CARE-PD canonical pickles | None |
| `run_sequence.py comparators` | CPU | CARE-PD canonical pickles | None |
| `run_biomech.py`, `run_full_population.py b1` | CPU (no `torch` in full-pop) | CARE-PD pickles + SMPL | None |
| `run_sequence.py multirocket`, `run_tuning.py m08`, `run_full_population.py b2` | CPU | CARE-PD pickles + SMPL | `M08` |
| `run_sequence.py train --family M05a`, `run_tuning.py` (`M05a`, `M05aF`) | CUDA GPU (original runs) | CARE-PD pickles + SMPL + H36M regressor + MotionBERT checkpoint | None |
| `run_sequence.py train --family M02/M04`, `run_tuning.py` (`M02`, `M04`) | CUDA GPU (original runs) | CARE-PD pickles + SMPL | `M02`, `M04` |
| `run_followup.py r8d`, `representation` | CUDA GPU | CARE-PD pickles | None |
| `run_provenance.py` | CPU (encoder probe supports CPU/CUDA) | CARE-PD pickles + original pickles / HumanML3D / MoMask files | None |

Original CPU tabular runs used `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`; the entry points set these defaults before importing NumPy. Keep `python -I` and keep both `--data-dir` and `--out-dir` outside the repository checkout.

---

## 2. External inputs and pinned digests

Obtain every dataset and third-party file separately under its own terms. No file below is redistributed here.

### CARE-PD canonical pickles

- Terms of use: <https://neurips2025.care-pd.ca/terms-of-use>
- Hugging Face: <https://huggingface.co/datasets/vida-adl/CARE-PD> (pinned commit `d53fe929aaacbd6822bcad5ef2b1d215401800b7`, folder `Canonicalized_SMPL_pickles/`)
- Borealis Dataverse: <https://doi.org/10.5683/SP3/TWIKMK>

Note that the Terms of Use text and the repository/Dataverse licence fields differ (see [README.md](../README.md#data)). Per-file byte counts, SHA-256 and MD5 are pinned in [scripts/care_pd/common.py](../scripts/care_pd/common.py) for `3DGait_canonical.pkl`, `BMCLab_canonical.pkl`, `PD-GaM_canonical.pkl` and `T-SDU-PD_canonical.pkl`.

### Third-party model files (never downloaded by this repository)

Passed with `--accept-third-party-terms` and verified by exact SHA-256 before opening (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) and [docs/sequence_protocol.md](sequence_protocol.md#families-and-third-party-material)):

| File | CLI flag | Pinned SHA-256 |
|---|---|---|
| `SMPL_NEUTRAL.npz` | `--smpl` | `064ec8db4c29c13a5d5680effd378d0080a52702978272edae08854320455f2e` |
| `J_regressor_h36m_correct.npy` | `--h36m-regressor` | `1835d64133d5f66bd80a814ab1c1dc0900ef01950f568320acf5f9390c1f2c8c` |
| `MB_release/latest_epoch.bin` | `--motionbert-checkpoint` | `02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8` |

---

## 3. Lawful external-module setup (`M02`, `M04`, `M08`)

For licensing reasons recorded in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), three components are omitted from this repository:

| Family | Component | Verified upstream repository | Licence note |
|---|---|---|---|
| `M02` | CTR-GCN | <https://github.com/Uason-Chen/CTR-GCN> | CC BY-NC 4.0 (incompatible with MIT) |
| `M04` | SkateFormer | <https://github.com/KAIST-VICLab/SkateFormer> | Conflicting MIT file and README research/education restriction |
| `M08` | MultiROCKET transform | <https://github.com/ChangWeiTan/MultiRocket> | Upstream code is GNU GPL v3; compatibility of the original transform with MIT is not established |

**Important limit on reproducibility:** A generic upstream installation does **not** implement the interface below and does **not** reproduce the original study numbers. Because the original adapter and transform files are not distributed, the `M02`, `M04` and `M08` rows (including the `b2` rows of `run_full_population.py`) cannot be reproduced from this repository alone. Nothing here grants rights to any upstream project or asserts numerical identity with the original runs for a user-supplied file.

If you are lawfully entitled to obtain and adapt an upstream implementation under its own terms, pass a single self-contained Python file outside the repository via `--network-module FAMILY=/path/to/file.py --accept-third-party-terms`. Only that single file is SHA-256-hashed into each stored unit record (helper imports are not hashed), and the file is executed directly.

### Interface contract for `M02` and `M04`

```python
def build(**options):  # returns a torch.nn.Module
    ...
# module.forward(x, mask) -> logits float32 (N, 3)
#   x:    float32 (N, 3, 64, 24) in SMPL 24-joint order
#   mask: bool    (N, 64); padded frames have mask == False and must be ignored
```

The 24-joint SMPL parent array used by the kinematics pipeline (`scripts/care_pd/sequence_kinematics.py`) is:

```python
SMPL_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
```

- `build()` with no keyword arguments must return the reference architecture.
- Reference settings and tuning keyword options:
  - `M02`: ten blocks, widths 64–128–256, stride 2 at blocks 5 and 8, three adjacency subsets, kernel 5 with dilations 1 and 2, no dropout. Tuning passes `base` (first-block width).
  - `M04`: depths 2–2–2–2, channels 96–192–192–192, 32 heads, kernel 7, partition sizes 8×8, 8×12, 8×8, 8×12. Tuning passes `attn_drop` (0.5) and `drop_path` (0.2).

### Interface contract for `M08`

```python
def build(seed, L):  # returns an object with fit() and transform()
    ...
# obj.fit(train_windows, run_seed)
#   train_windows: list of read-only float arrays (n_windows, 69, L), one per training walk
# obj.transform(X) -> finite float array (n, F) with fixed F across calls
#   X: float64 (n, 69, L)
```

- `69` channels correspond to the 23 non-root SMPL joints × 3 coordinates (root-centred).
- Window stride is `L // 2` (32 for `L = 64`, 17 for `L = 35`).
- `fit` must read only `train_windows` and be deterministic given `(seed, run_seed)`. `scripts/care_pd/sequence_multirocket.py` handles walk-level window averaging, training-only standardisation, class-balanced ridge regression and fusion.
- Pass the **same** `--network-module M08=FILE` to `run_sequence.py` (`multirocket` and `score`), `run_tuning.py`, and `run_full_population.py b2`.

Without a module for `M02`, `M04` or `M08`, omit that family explicitly (`--give-up` in `run_sequence.py score`, `--families` in `run_tuning.py prepare`, `--give-up b2` in `run_full_population.py score`). Omitted families are marked incomplete and multiplicity divisors do not shrink.

---

## 4. Ordered commands

Set paths outside the checkout (`DATA` and `OUT`) and use the repository root as working directory. Completed results are never overwritten (exit code `10`).

### Step 0: Verify installation on fabricated data (no CARE-PD data needed)

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I -B tests/run_all.py
```

### Step 1: Speed-only and tabular controls (CPU only, no third-party files)

```bash
python -I scripts/care_pd/schema_check.py --all --data-dir "$DATA"
python -I scripts/care_pd/run_p0.py --data-dir "$DATA" --out-dir "$OUT"
python -I scripts/care_pd/run_p1.py --data-dir "$DATA" --out-dir "$OUT"
python -I scripts/care_pd/run_followup.py r1c --data-dir "$DATA" --out-dir "$OUT"
python -I scripts/care_pd/run_benchmark.py --data-dir "$DATA" --out-dir "$OUT"
python -I scripts/care_pd/run_ordinal.py search1 --data-dir "$DATA" --out-dir "$OUT"
python -I scripts/care_pd/run_ordinal.py search2 --data-dir "$DATA" --out-dir "$OUT"
python -I scripts/care_pd/run_ordinal.py multiobjective --data-dir "$DATA" --out-dir "$OUT"
```

If you only need the speed-only and `r1c` table-completion metrics (without tuning `S0`/`S2` contrasts), run:

```bash
python -I scripts/care_pd/run_table_completion.py --data-dir "$DATA" --out-dir "$OUT"
```

If you also plan to run `run_sequence.py` and `run_tuning.py`, wait until Step 3 finishes and run `run_table_completion.py` once with `--include-tuning-deltas --check-sequence-comparators` (because it writes once per `--out-dir`).

### Step 2: Sequence models (`run_sequence.py`) and biomechanical descriptors (`run_biomech.py`)

```bash
# P1 comparator replay and historical 2,000-draw additions (CPU, no SMPL):
python -I scripts/care_pd/run_sequence.py comparators --data-dir "$DATA" --out-dir "$OUT"

# Biomechanical descriptors (CPU, needs SMPL):
python -I scripts/care_pd/run_biomech.py features --data-dir "$DATA" --out-dir "$OUT" \
  --smpl "$SMPL" --accept-third-party-terms
python -I scripts/care_pd/run_biomech.py select --data-dir "$DATA" --out-dir "$OUT"
python -I scripts/care_pd/run_biomech.py score --data-dir "$DATA" --out-dir "$OUT"

# Sequence models (omit --family / pass --give-up for families without user modules):
python -I scripts/care_pd/run_sequence.py train --family M05a --data-dir "$DATA" --out-dir "$OUT" \
  --smpl "$SMPL" --h36m-regressor "$H36M" --motionbert-checkpoint "$MB_CKPT" --accept-third-party-terms
# Optional with user modules:
# python -I scripts/care_pd/run_sequence.py train --family M02 ... --network-module M02="$MOD_M02"
# python -I scripts/care_pd/run_sequence.py train --family M04 ... --network-module M04="$MOD_M04"
# python -I scripts/care_pd/run_sequence.py multirocket ... --network-module M08="$MOD_M08"
python -I scripts/care_pd/run_sequence.py score --data-dir "$DATA" --out-dir "$OUT" \
  --give-up M02 M04 M08
```

### Step 3: Bounded tuning (`run_tuning.py`), table completion and full-population extension

```bash
# Run in order (restrict --families in prepare if skipping M02/M04/M08):
for step in prepare cpu_tab m08 fbp ref screen confirm expand confirm final readout score; do
  python -I scripts/care_pd/run_tuning.py "$step" --data-dir "$DATA" --out-dir "$OUT" \
    --smpl "$SMPL" --h36m-regressor "$H36M" --motionbert-checkpoint "$MB_CKPT" \
    --network-module M02="$MOD_M02" --network-module M04="$MOD_M04" --network-module M08="$MOD_M08" \
    --accept-third-party-terms
done

# Completed manuscript-table metrics (run once per --out-dir; CPU only, no torch):
python -I scripts/care_pd/run_table_completion.py --data-dir "$DATA" --out-dir "$OUT" \
  --include-tuning-deltas --check-sequence-comparators

# Full-population evaluation of three-grade arms (CPU only, no torch):
python -I scripts/care_pd/run_full_population.py audit --data-dir "$DATA" --out-dir "$OUT"
python -I scripts/care_pd/run_full_population.py b1 --data-dir "$DATA" --out-dir "$OUT" \
  --smpl "$SMPL" --accept-third-party-terms
# Optional (requires M08 module and completed sequence multirocket):
# python -I scripts/care_pd/run_full_population.py b2 --data-dir "$DATA" --out-dir "$OUT" \
#   --smpl "$SMPL" --network-module M08="$MOD_M08" --accept-third-party-terms
# Add --give-up b2 if you did not run b2:
python -I scripts/care_pd/run_full_population.py score --data-dir "$DATA" --out-dir "$OUT"
```

### Supporting exploratory analyses (Q1–Q3)

- `run_followup.py` families `r8a`, `r8b`, `r8c`, `r8d` (CUDA), `representation` (CUDA, after `r8d`), `abcd`, and `abcd_a`–`abcd_d`; see [docs/extended_protocol.md](extended_protocol.md).
- `run_provenance.py` (`encoder-precheck`, `encoder-probe`, `root-parity --first|--rest`, `root-speed`, plus explicit `fetch-encoder-inputs` and `fetch-originals` commands); see [docs/provenance_protocol.md](provenance_protocol.md).

---

## 5. Historical draw families and sign conventions

Four participant-cluster bootstrap draw families are used across the analyses and are **never mixed**:

| Draw family label | Draws | Seed | Population | Generator |
|---|---:|---|---|---|
| `p1_2000` | 2,000 | `20261030` | Grades 0–2 | `p1_core.Scorer` |
| `r1c_500` | 500 | `20261030` | Grades 0–2 | `p1_core.Scorer` |
| `sequence_50000` | 50,000 | `20261211` | Grades 0–2 | `sequence_metrics.draw_set` (SHA-256 verified) |
| `benchmark_50000` | 50,000 | `20261205 + cohort_index` | Grades 0–3 | `benchmark_metrics.cluster_counts` |

Because the same predictions of speed alone (`S`) can be scored under `p1_2000`, `sequence_50000` or `benchmark_50000`, its 95% confidence interval bounds differ slightly across those three families. Every metric block emitted by `run_table_completion.py` carries its own `draw_family` label.

**MAE sign convention:** In `run_p1.py`, `run_followup.py`, `run_benchmark.py`, `run_ordinal.py search1`, `run_ordinal.py search2`, `run_sequence.py`, `run_tuning.py`, `run_biomech.py`, `run_full_population.py` and `run_table_completion.py`, contrasts are raw differences (`arm - comparator`), so a **negative** MAE difference favours `arm`. In `run_ordinal.py multiobjective`, contrasts are flipped to the **improvement** scale (`multiobjective_metrics.sign`), so a **positive** MAE contrast favours the selector.

**Formatting:** Fixed decimal formatting uses round-half-to-even (Python `f"{x:.{dp}f}"`) with the leading sign stripped from formatted zero (`-0.000` → `0.000`, `+0.00` → `0.00`). Four-grade metrics for the three-grade-trained fixed logistic regression and source-cutpoint models, and for ordinal search I and the multi-objective selectors, are reported to 2 decimal places; other reported cells use 3 decimal places unless noted below.

---

## 6. Mapping from manuscript tables to local output paths

All files below are written under `OUT/`. Summary files (`OUT/*.json`) omit per-cohort values and small-group channels; full metrics (including per-cohort values and grade-specific sensitivities `S0`–`S3`) reside in `OUT/restricted/<analysis>/score/result.json` (mode `0600`). Neither file is a disclosure review.

### Primary three-grade speed, pose and kinematic controls (P0 / P1; Table 3 / `tab:deep` panel d)

| Reported quantity | Command | Local file and JSON path | Draw family | CI | Rounding |
|---|---|---|---|---|---|
| `P0` fixed LR (`S`, `P`, `PS`, `D`, `S_D`) macro-F1 | `run_p0.py` | `p0.json` → `arms.<ARM>.M` | `p1_2000` | 95% | 3 dp |
| `P1` strong arms (`S`, `K`, `KS`, `P`, `PS`, `D`) `LEG`, `BA`, `MAE` | `run_p1.py` | `p1_strong_models.json` → `arms_inductive_strong.<ARM>.<metric>.M` | `p1_2000` | 95% | 3 dp |
| `P1` `PS - S` and exploratory `LEG` contrasts | `run_p1.py` | `p1_strong_models.json` → `primary.contrast.M`, `contrasts_exploratory_inductive.<A>_minus_<B>.M` | `p1_2000` | 95% | 3 dp |
| `P1` `S`, `K`, `KS`, `P`, `PS` `QWK`, `S0`–`S2` (and `S+P` `S0`–`S2` at 2 dp in `tab:clinical`/`tab:supp-delta`) | `run_sequence.py comparators` | `restricted/sequence/replay/replay_receipt.json` → `p1_historical_additions.arms_qwk_and_sensitivity.<ARM>.<metric>.M` and `paired_contrasts.<A>_minus_S.<metric>.M` | `p1_2000` | 95% | 3 dp (2 dp for `S+P` `S0`–`S2`) |
| `P0` fixed LR (`LR_C1`) on grades 0–2 (`LEG`, `BA`, `QWK`, `MAE`, `S0`–`S2` and delta vs `S`) | `run_table_completion.py` | `restricted/table_completion/score/result.json` → `level.fixed_lr_t3_p1.<M>`, `delta.fixed_lr_t3_p1.<M>` (also `table_completion.json` for `LEG/BA/QWK/MAE`) | `p1_2000` | 95% | 3 dp |

### Motion models and engineered features (`tab:deep`, Table 4; `tab:supp-budget`)

| Panel / rows | Command | External module | Local file and JSON path | Draw family | CI | Rounding |
|---|---|---|---|---|---|---|
| (a) Full recipes (`M02`, `M04`, `M05a`, `M08_s1_L64`) alone & fused, and reference `S` | `run_sequence.py` | `M02`, `M04`, `M08` | `restricted/sequence/score/result.json` → `body.controls.S`, `body.secondary_<KEY>.arms.<native\|fused>.<metric>.M` | `sequence_50000` | 95% | 3 dp |
| (a) Primary fused minus `S` (`LEG`) | `run_sequence.py` | `M02`, `M04`, `M08` | `restricted/sequence/score/result.json` → `body.primary.slots.<slot>.macro_f1.M` (also `sequence.json` → `primary`) | `sequence_50000` | 99.375% (Bonferroni over 8) | 3 dp |
| (b)–(c) Matched-budget `REF` and `TUNED` levels (`M02`, `M04`, `M05a`, `M08`, `M05aF`, `S.REF`, `S.TUNED`) | `run_tuning.py` | `M02`, `M04`, `M08` | `restricted/tuning/score/result.json` → `tuning_scores_R3_<FAM>_arms.json.body.arms.<ARM>.<metric>.M` (base in `tuning_scores_R3_base.json`) | `sequence_50000` | 95% | 3 dp |
| (b)–(c) Primary fused minus matched `S` (`LEG`) | `run_tuning.py` | `M02`, `M04`, `M08` | `restricted/tuning/score/result.json` → `tuning_scores_overview.json.body.d1_primary_family.R3\|<FAM>\|<REF\|TUNED>` (also `tuning.json` → `d1_primary_family`) | `sequence_50000` | 99.79% (Bonferroni over 24); `M05aF` 95% | 3 dp |
| (d) `S+K`, `S+P` (`KS.REF`, `PS.REF`) fused levels & `LEG` delta | `run_tuning.py` | None | `restricted/tuning/score/result.json` → `tuning_scores_R3_base.json.body.arms.<ARM>` and `contrasts.<ARM>_minus_S.REF` | `sequence_50000` | 95% | 3 dp |
| (d) Biomechanical descriptors (`S`, `B`, `S+B`) levels & `S+B - S` `LEG` delta | `run_biomech.py` | None (needs SMPL) | `restricted/biomech/score/result.json` → `biomech_R3.json.body.arms.<ARM>`, `primary_family.contrasts.S+B_minus_S` (also `biomech.json`) | `sequence_50000` | 95% levels; 97.5% (Bonferroni over 2) delta | 3 dp |

### Four-grade speed benchmark (`tab:benchmark`, Table 5)

| Panel / row | Command | Local file and JSON path | Draw family | CI | Rounding |
|---|---|---|---|---|---|
| (a) Fixed LR (`0–2`) `OFF`, `UNI`, `FIX`, `LEG` | `run_table_completion.py` | `table_completion.json` → `level.fixed_lr_t4.<M>` (full in `restricted/table_completion/score/result.json`) | `benchmark_50000` | 95% | 2 dp (`OFF/UNI/FIX`), 3 dp (`LEG`) |
| (a) Source-selected primary (`0–2`, `A0`) `LEG` | `run_benchmark.py` (and `run_table_completion.py`) | `benchmark.json` → `arms.A0_P1_REPLAY.legacy_p1_macro_f1_rows012` (also `restricted/table_completion/score/result.json` → `level.a0_speed_t4.LEG`) | `benchmark_50000` | 95% | 3 dp |
| (a) Source-estimated cutpoints (`0–2`) `OFF`, `UNI`, `FIX`, `LEG` | `run_table_completion.py` | `table_completion.json` → `level.source_cutpoints_t4.<M>` (full in `restricted/table_completion/score/result.json`) | `benchmark_50000` | 95% | 2 dp (`OFF/UNI/FIX`), 3 dp (`LEG`) |
| (a) Source-selected four-grade (`0–3`, `A1`) `OFF`, `UNI`, `FIX`, `LEG` | `run_benchmark.py` + `run_table_completion.py` | `table_completion.json` → `level.a1_speed_t4.<M>` (`OFF/UNI/LEG` also in `benchmark.json` → `arms.A1_G3IN_OFFICIAL`) | `benchmark_50000` | 95% | 3 dp |
| (a) Ordinal search I selector (`0–3`) `OFF`, `UNI`, `FIX` | `run_ordinal.py search1` | `restricted/search1/score/result.json` → `arms.PRIMARY.<metric>.M_equal_cohort` (also `search1.json`) | `benchmark_50000` | 95% | 2 dp |
| (a) Ordinal search II selector (`0–3`) `OFF`, `UNI`, `FIX`, `LEG` | `run_ordinal.py search2` | `restricted/search2/score/result.json` → `arms.PRIMARY_FULL_SELECTOR.<metric>.M_equal_cohort` (also `search2.json`) | `benchmark_50000` | 95% | 3 dp |
| (b) Fixed LR minus primary (`LEG`) | `run_table_completion.py` | `table_completion.json` → `delta.fixed_lr_t3_p1.LEG` | `p1_2000` | 95% | 3 dp |
| (b) Source cutpoints minus primary (`LEG`) | `run_followup.py r1c` (and `run_table_completion.py`) | `r1c.json` → `D1.arms.S.source_threshold_minus_argmax.M` (also `table_completion.json` → `delta.source_cutpoints_t3.LEG`) | `r1c_500` | 95% | 3 dp |
| (c) Published LOCO rows (POTR, MotionAGFormer, STRIDE, BioGait) | External literature (not generated here) | Transcribed published values only | n/a | n/a | As printed |

Note: `run_table_completion.py` also stores `a0_speed_t4`, `fixed_lr_t4` / `source_cutpoints_t4` `BA/QWK/MAE`, and `delta.fixed_lr_t4` / `delta.source_cutpoints_t4` (including `99.1667` Bonferroni-over-6 intervals) strictly inside `restricted/table_completion/score/result.json` (withheld from `table_completion.json`).

### Agreement and per-grade sensitivity (`tab:clinical`, Table 6; `tab:supp-delta`)

| Panel / row | Command | Local file and JSON path | Draw family | CI | Rounding |
|---|---|---|---|---|---|
| (a) `S` and fixed LR levels (`LEG`, `BA`, `QWK`, `MAE`, `S0`–`S2`) | `run_sequence.py` (or `run_table_completion.py`) | `restricted/table_completion/score/result.json` → `level.sequence_speed_t3`, `level.fixed_lr_t3_seq` (also `restricted/sequence/score/result.json` → `body.controls.<S\|S_LR>`) | `sequence_50000` | 95% | 3 dp |
| (a) Fixed LR minus `S` delta (`tab:supp-delta`) | `run_table_completion.py` | `restricted/table_completion/score/result.json` → `delta.fixed_lr_t3_seq.<M>` | `sequence_50000` | 95% | 3 dp |
| (a) Source cutpoints levels & deltas | `run_followup.py r1c` + `run_table_completion.py` | `restricted/table_completion/score/result.json` → `level.source_cutpoints_t3.<M>`, `delta.source_cutpoints_t3.<M>` | `r1c_500` for `LEG/BA/MAE` level & `LEG` delta; `sequence_50000` for `QWK/S0–S2` level & `BA/QWK/MAE/S0–S2` delta | 95% | 3 dp |
| (a) `S` + MotionBERT / CTR-GCN / SkateFormer / MultiROCKET levels & deltas | `run_sequence.py` | `restricted/sequence/score/result.json` → `body.secondary_<KEY>.arms.fused.<metric>.M` and `contrasts.fused_minus_S.<metric>.M` | `sequence_50000` | 95% | 3 dp |
| (a) `S+K` (`KS.REF`) levels; `S+P` (`PS.REF`) `LEG/BA/QWK/MAE` | `run_tuning.py` | `restricted/tuning/score/result.json` → `tuning_scores_R3_base.json.body.arms.<KS\|PS>.REF.<metric>.M` | `sequence_50000` | 95% | 3 dp |
| (a) `S+K` minus `S` `S0`, `S2` deltas (and other `R3` reference-arm `S0`, `S2` deltas) | `run_table_completion.py --include-tuning-deltas` | `restricted/table_completion/score/result.json` → `tuning_deltas_t3.<ARM>_minus_S.REF.<S0\|S2>` (includes `ci_levels.99.0000` Bonferroni over 5 for `KS.REF`) | `sequence_50000` | 95% (99.00% post hoc family) | 3 dp |
| (a) `S+P` `S0`–`S2` levels & deltas | `run_sequence.py comparators` | `restricted/sequence/replay/replay_receipt.json` → `p1_historical_additions` (`PS` and `PS_minus_S`) | `p1_2000` | 95% | 2 dp |
| (b) Biomechanics `S`, `S+B`, `B` (`LEG/BA/QWK/MAE` + 3-cohort `S0`–`S2` + `S+B - S` `BA/QWK/MAE`) | `run_biomech.py` | `restricted/biomech/score/result.json` → `biomech_R3.json.body.arms.<ARM>`, `sensitivity_mean_publishable`, `contrasts.S+B_minus_S` | `sequence_50000` | 95% | 3 dp |
| (c) `A1` (`0–3`) `OFF`, `BA`, `QWK`, `MAE`, `S0`–`S2` | `run_benchmark.py` + `run_table_completion.py` | `restricted/table_completion/score/result.json` → `level.a1_speed_t4.<M>` (`S0`–`S2` also in `multiobjective` `tasks.T4.arms.ANCHOR`) | `benchmark_50000` | 95% | 3 dp |
| (c) Ordinal search II selector (`0–3`) `OFF`, `BA`, `QWK`, `MAE` | `run_ordinal.py search2` | `restricted/search2/score/result.json` → `arms.PRIMARY_FULL_SELECTOR.<metric>.M_equal_cohort` (also `search2.json`) | `benchmark_50000` | 95% | 3 dp |

### Ordinal, calibration and multi-objective tables (`tab:ordinal`, `tab:supp-objective`, `tab:supp-ablation`, `tab:supp-prob`)

| Table / rows | Command | Local file and JSON path | Draw family | CI | Rounding |
|---|---|---|---|---|---|
| Search I arms, ablations & `PRIMARY - A1` | `run_ordinal.py search1` | `restricted/search1/score/result.json` → `arms.<ARM>.<metric>.M_equal_cohort`, `contrasts.family.D1_PRIMARY_minus_A1.M_equal_cohort` (also `search1.json`) | `benchmark_50000` | 95% (98.33% Bonferroni-3 in `family`) | 2 dp |
| Search II arms, ablations, `PRIMARY - A1` & probability scores (`Brier`, `RPS`, `NLL`) | `run_ordinal.py search2` | `restricted/search2/score/result.json` → `arms.<ARM>.<metric>.M_equal_cohort`, `contrasts.family`, `contrasts.secondary_and_ablations` (also `search2.json`) | `benchmark_50000` | 95% (98.33% Bonferroni-3 in `family`) | 3 dp |
| Multi-objective `T3` and `T4` selectors (`FULL_O1`–`FULL_O6`), anchors (`ANCHOR`) & 24 primary contrasts | `run_ordinal.py multiobjective` | `restricted/multiobjective/score/result.json` → `tasks.<T3\|T4>.arms.<ARM>.<metric>.M`, `families.primary.members.<task>:<obj>:vs_anchor` (also `multiobjective.json`; `T3` anchor also in `table_completion` → `level.a0_speed_t3_bench`) | `benchmark_50000` | 95% levels; 99.79% Bonferroni-24 (improvement scale) | 2 dp (3 dp anchors) |

### Full-population official-F1 contrasts for three-grade arms

| Rows | Command | External module | Local file and JSON path | Draw family | CI | Rounding |
|---|---|---|---|---|---|---|
| 7 primary `OFF` contrasts (`KS.REF`, `PS.REF`, `biomech.S+KS`, `biomech.S+B`, `sequence.M08+S`, `tuning.M08.F.REF`, `tuning.M08.F.TUNED`) and 5 descriptive rows | `run_full_population.py` (`b1`, `b2`, `score`) | `M08` for `b2` only (both need SMPL) | `full_population.json` (mode `0600`) and `restricted/full_population/score/result.json` → `levels`, `rows.<ROW>.contrast` | `benchmark_50000` | 99.29% Bonferroni-7 primary; 95% descriptive | 2 dp |

---

## 7. Deliberate exclusions

The following items are intentionally absent from this repository and are not gaps to fill by approximation:

- **Figure-generation, plotting and layout code or assets:** None is included, matching the repository's code-only numerical reproduction scope.
- **External literature rows:** Values cited for POTR, MotionAGFormer, STRIDE, BioGait, Caiola et al. and GaitPD are transcribed published numbers, not outputs of this repository.
- **Omitted third-party components:** CTR-GCN (`M02`), SkateFormer (`M04`), MultiROCKET transform (`M08`), SMPL (`SMPL_NEUTRAL.npz`), the 17-joint regressor (`J_regressor_h36m_correct.npy`) and the MotionBERT checkpoint (`MB_release/latest_epoch.bin`).
- **Never-run architectures:** 2s-AGCN, HD-GCN, InceptionTime, PoseC3D, MotionBERT-Lite and a DSTformer trained from scratch.
- **Full-population extensions not run:** Deep sequence families (`M02`, `M04`, `M05a`, `M05aF`) on all labelled walks (GPU-only; not executed in the study), `P1` `K` alone and `P` alone on all labelled walks (no walk-level predictions stored by `P1`), and non-primary MultiROCKET settings (`s1_L35`, `s2_L64`, `s3_L64`).
- **Disclosure review:** `run_table_completion.py` and `run_full_population.py` write summaries with mode `0600` and withhold obvious per-cohort and small-group fields (few participants hold grade 3), but no automated disclosure check is distributed here. Review every local aggregate under your data-use terms before sharing.

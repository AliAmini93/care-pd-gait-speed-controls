# CARE-PD gait speed controls

Code for matched speed controls, diagnostic comparisons, rating-unit sensitivity, within-cohort evaluation, learned temporal representations and residual corrections in CARE-PD gait grading.

It compares a one-number speed proxy with pose and kinematic summaries under leave-one-cohort-out evaluation. Both arms get the same model selection, which uses source cohorts only, and uncertainty comes from a paired bootstrap over people.

**This repository holds code only.** It contains no data, results, trained models or figures. This code does not support diagnosis, prognosis or clinical deployment, and it does not establish speed as a biomarker.

## What it does

| Stage | Question | Model | Selection |
|---|---|---|---|
| P0 | Does speed alone beat a uniform guesser? Does adding 138 pose statistics improve on speed? | One fixed logistic regression | None |
| P1 | Does the second answer change with stronger learners? | Six logistic, random-forest and gradient-boosting candidates | Inner leave-one-cohort-out over source cohorts only, per arm and per fold |

P1 came after P0's results had been seen, and both stages use identical participants. Treat P1 as a sensitivity analysis of P0; it does not replicate P0 independently. Decision rules were fixed internally before scoring and were not publicly registered. [docs/protocol.md](docs/protocol.md) gives the full method.

## Data

No CARE-PD file is included or licensed here. Obtain the data yourself from its official sources and read its terms first:

- Terms of use: <https://neurips2025.care-pd.ca/terms-of-use>
- Hugging Face: <https://huggingface.co/datasets/vida-adl/CARE-PD>
- Borealis Dataverse: <https://doi.org/10.5683/SP3/TWIKMK>

**The licence statements differ.** When checked on 2026-10-31, the Terms of Use text said CC BY-NC 4.0, while the Hugging Face licence field and the Dataverse licence said CC BY-NC-ND 4.0. Whether your use is permitted is your decision, and nothing here gives legal advice or grants rights. The terms also forbid attempts to identify or contact participants, and they require citation of the database and of the original paper for each cohort you use.

The analysis reads these four files from `Canonicalized_SMPL_pickles/` at Hugging Face commit `d53fe929aaacbd6822bcad5ef2b1d215401800b7`. Each file's size, SHA-256 and MD5 are pinned in [scripts/care_pd/common.py](scripts/care_pd/common.py), and any mismatch stops the run.

`3DGait_canonical.pkl`, `BMCLab_canonical.pkl`, `PD-GaM_canonical.pkl`, `T-SDU-PD_canonical.pkl`

If you are entitled to use the data, the optional downloader fetches those exact files. It does nothing without an explicit flag:

```bash
python -I scripts/care_pd/fetch_canonical.py --first --data-dir /path/to/care_pd --accept-care-pd-terms
python -I scripts/care_pd/schema_check.py --first --data-dir /path/to/care_pd
python -I scripts/care_pd/fetch_canonical.py --rest --data-dir /path/to/care_pd --accept-care-pd-terms
```

Keep data and results outside version control. `.gitignore` is a backstop, not a guarantee.

## Quick start: tests only, no data needed

Use any Python 3.11 environment. Run from the repository root.

```bash
pip install -r requirements.txt

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I -B tests/run_all.py
```

Each script ends with its own `*_PASS` line. Tests use fabricated data only and do not download CARE-PD files.

## Running on the real files

P1 needs a completed P0 result in the same `--out-dir`.

```bash
python -I scripts/care_pd/schema_check.py --all --data-dir /path/to/care_pd
python -I scripts/care_pd/run_p0.py --data-dir /path/to/care_pd --out-dir /path/to/results
python -I scripts/care_pd/run_p1.py --data-dir /path/to/care_pd --out-dir /path/to/results
```

| File in `--out-dir` | Contents |
|---|---|
| `p0.json` | Aggregate P0 metrics, intervals, verdict and provenance |
| `p1_strong_models.json` | Aggregate P1 metrics, intervals, verdict and provenance |
| `p1_attempts.local.tsv` | Attempt record: one retry after a pre-score stop, none after scoring starts |

**Exit codes:** 0 complete, 10 refused because a result or scored attempt exists, 20 a stop check failed. A completed result is never overwritten; use a new `--out-dir` for a new run.

**Stop checks run before any model is fitted.** They cover the file hashes, the restricted pickle reader, subject and class counts, non-finite values and low-speed shares. P1 also requires the exact library versions below and must reproduce P0's five mean scores through its own code path within `1e-9`.

**Cost.** The original runs used one CPU thread and an 8 GiB address-space limit, with time limits of 1 hour for P0 and 3 hours for P1. The null analyses have time budgets of 40 and 90 minutes. A slower machine may finish fewer null draws, and the output records the number completed. The entry points default to one BLAS and OpenMP thread unless you set otherwise.

### What has and has not been verified

- **Algorithm modules.** `common.py`, `p0_core.py` and `p1_core.py` differ from the code behind the original private runs only in comments, docstrings and how the data path is passed in. This was checked with a syntax-tree comparison, and with byte-identical aggregate output from both versions on fabricated data.
- **Entry points.** `run_p0.py`, `run_p1.py`, `schema_check.py` and `fetch_canonical.py` are portable rewrites of the original scripts. They have been tested on fabricated pickles and a stubbed network only. **They have not been run on the real CARE-PD files in this layout.**
- **Reproducing a number.** Expect exact agreement only with the same library versions and thread settings, and treat any difference as something to investigate.

## Follow-up analyses

After P0 and P1, use `run_followup.py` with explicit `--data-dir` and `--out-dir` paths outside the checkout. The families are `r1c`, `r8a`, `r8b`, `r8c`, `r8d`, `representation`, `abcd`, and the separate development commands `abcd_a` through `abcd_d`. Run `r8d` before `representation`. Both learned-model CLI families require CUDA; their numerical kernels have fabricated CPU tests. Every analysis writes local aggregates only.

```bash
python -I -B scripts/care_pd/run_followup.py --help
python -I -B scripts/care_pd/run_followup.py r1c --data-dir /path/to/care_pd --out-dir /path/to/results
```

See [the complete follow-up contract](docs/extended_protocol.md) before running. It documents the preserved oracle/transductive labels, the unscored environmental candidate, the non-nested shrinkage limitation, and the absence of public figure generators.

## Data provenance and frozen-encoder probe

`run_provenance.py` ports four further exploratory families: record-level comparisons of the publishers' original annotated files with the canonical release (no model fitted), a speed-source sensitivity of the P1 contrast using the original root trajectories, a label-free pre-check of the benchmark's encoder inputs, and a source-only probe of the benchmark's frozen MoMask encoder against a speed scalar. Its two fetch commands download pinned files only with `--accept-care-pd-terms`. The encoder modules need `einops`. The four `scripts/care_pd/vendor_momask_*.py` files are third-party MIT code, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No checkpoint, normalization file or data file is included, and none of these commands has been run on the real files in this layout.

```bash
python -I -B scripts/care_pd/run_provenance.py --help
python -I -B scripts/care_pd/run_provenance.py encoder-precheck --data-dir /path/to/care_pd --out-dir /path/to/results
```

[docs/provenance_protocol.md](docs/provenance_protocol.md) gives the inputs, order, protocol classes and limits. [docs/q2_port_exceptions.tsv](docs/q2_port_exceptions.tsv) lists every deviation from the frozen source.

## Benchmark conventions, ordinal searches and pose models

These analyses extend the study after P0, P1 and the follow-ups. All are exploratory, and all reuse the same cohorts.

| Command | Analysis | Needs | Protocol |
|---|---|---|---|
| `run_benchmark.py` | Speed only: three-grade replay of P1 and four-grade training, under separate F1 conventions | P0, P1 | [benchmark](docs/benchmark_protocol.md) |
| `run_table_completion.py` | Scores sealed predictions for fixed logistic regression, source-estimated cutpoints, `A1` fixed-label F1 / sensitivities, and optional tuning `S0`/`S2` contrasts under their exact historical draw families (CPU only, schema `table_completion_v1`) | P0, P1, R1C, benchmark (optional: tuning, sequence) | [reproduction guide](docs/reproduction_guide.md) |
| `run_ordinal.py search1`, `search2` | Two independent ordinal searches of 36 recipes each | benchmark | [ordinal](docs/ordinal_protocol.md) |
| `run_ordinal.py multiobjective` | Six objectives on a three-grade and a four-grade task | benchmark, search1 | [ordinal](docs/ordinal_protocol.md) |
| `run_sequence.py` | CTR-GCN, SkateFormer, MotionBERT and MultiROCKET, alone and fused with speed | P0, P1, third-party files, your own modules | [sequence](docs/sequence_protocol.md) |
| `run_tuning.py` | Bounded source-only tuning: within cohort, pooled, leave one cohort out | sequence | [sequence](docs/sequence_protocol.md) |
| `run_biomech.py` | 25 candidate biomechanical descriptors with a matched candidate grid | SMPL model | [sequence](docs/sequence_protocol.md) |
| `run_full_population.py` | Thirteen three-grade arms of the tuning, descriptor and sequence analyses, fitted once again and scored on all labelled walks, grade 3 included (CPU only) | P0, P1, benchmark, tuning, biomech, sequence (MultiROCKET) | [full population](docs/full_population_protocol.md) |

```bash
python -I scripts/care_pd/run_benchmark.py --data-dir /path/to/care_pd --out-dir /path/to/results
python -I scripts/care_pd/run_table_completion.py --data-dir /path/to/care_pd --out-dir /path/to/results
python -I scripts/care_pd/run_ordinal.py search1 --data-dir /path/to/care_pd --out-dir /path/to/results
python -I scripts/care_pd/run_biomech.py --help
python -I scripts/care_pd/run_full_population.py --help
```

See [docs/reproduction_guide.md](docs/reproduction_guide.md) for the complete ordered run commands, hardware requirements, external-module contracts (`M02`, `M04`, `M08`) and exact mapping from manuscript tables to local JSON paths.

Four things to know before you start:

- **Three components are missing on purpose.** The CTR-GCN and SkateFormer networks and the MultiROCKET transform are not distributed for licence reasons. You can pass your own file for each. Without it, you leave that family out by name and it is reported as incomplete. Only MotionBERT is complete here, so the four-family comparison cannot be reproduced from this repository alone.
- **Nothing third-party is downloaded.** SMPL, the 17-joint regressor and the MotionBERT checkpoint must be your own copies, and you must confirm that you may use them.
- **F1 conventions are never mixed.** The legacy, filtered, official, union and fixed four-grade F1 are different measures and are reported separately.
- **The `restricted/` folder is private.** It holds row-level predictions and per-cohort values. The summary next to it holds equal-cohort values only and leaves out values about grade 3 alone, but it is not a disclosure review.

`run_full_population.py` changes only the scoring population. It refits each arm as recorded, checks the refit against the stored grade 0-2 predictions (1e-9, identical decisions) and only then predicts the grade-3 walks with the same fitted models. An arm that fails this check is not scored. Grade 3 never enters a fit, so its recall is zero by construction. P1's K alone and P alone, the other MultiROCKET settings and the GPU families are not covered.

No training, selection or fusion step uses a held-out grade. Two preparatory steps do read them: the participant folds of `run_tuning.py` and `run_biomech.py` are stratified by grade, and `run_sequence.py comparators` refits your P1 arms, checks the three main ones (`S`, `PS`, `KS`) against your P1 output and adds a few descriptive metrics for them. The predictions of each new analysis are sealed on disk before they are scored, and each analysis is scored once. Equality with the original kernels was checked on fabricated data only.

## Repository layout

The original P0/P1 implementation is preserved. Portable follow-up kernels, an explicit input/output wrapper and synthetic tests extend it. [docs/extended_protocol.md](docs/extended_protocol.md) gives coverage, expected ordering, upstream contracts and verification limits. Manuscript figure-generation and layout utilities are excluded; none of the five publication figures has a public regeneration entry point here.


```
scripts/care_pd/common.py           pins, schema reading, fail-closed pickle reader
scripts/care_pd/p0_core.py          speed and pose features, P0 arms, metrics, bootstrap, verdict
scripts/care_pd/p1_core.py          kinematic features, candidates, source-only selection, null, verdict
scripts/care_pd/run_p0.py           P0 command-line entry point
scripts/care_pd/run_p1.py           P1 command-line entry point
scripts/care_pd/schema_check.py     pre-metric checks, aggregate output only
scripts/care_pd/fetch_canonical.py  optional download; requires an explicit flag
tests/                              synthetic tests; no real data
docs/protocol.md                    method, thresholds and verdict rules

scripts/care_pd/run_benchmark.py    four-grade benchmark comparison (benchmark_*.py)
scripts/care_pd/run_table_completion.py  completed table metrics from sealed predictions (table_completion_score.py)
scripts/care_pd/run_ordinal.py      ordinal searches (search1_*.py, search2_*.py, multiobjective_*.py)
scripts/care_pd/run_sequence.py     sequence families and speed fusion (sequence_*.py)
scripts/care_pd/run_tuning.py       bounded tuning in three regimes (tuning_*.py)
scripts/care_pd/run_biomech.py      biomechanical descriptors (biomech_*.py)
scripts/care_pd/run_full_population.py  three-grade arms scored on all labelled walks (fullpop_*.py)
docs/extension_contract.tsv         hash of every ported function and its relation to the original
docs/reproduction_guide.md          ordered commands, external-module setup and table-to-output mapping
LICENSES/                           licence text of derived third-party code
```

## Tested environment

Python 3.11.15, NumPy 1.26.4, SciPy 1.16.0, scikit-learn 1.6.1 and torch 2.9.1+cu128. CUDA was unavailable during portable-layout verification; GPU checks and real-data equality remain unverified. `run_p1.py` stops on any other NumPy, SciPy or scikit-learn version. `run_p0.py` records its versions and does not enforce them. GitHub Actions runs the synthetic tests on Python 3.11 with the versions pinned in `requirements.txt`; it downloads no dataset.

## Limitations

- **Four cohorts.** Intervals cover sampling of people within these cohorts. They do not cover refits or unseen sites.
- **Labels.** Gait items that may underlie these labels (MDS-UPDRS 3.10, and item 29 of the 1987 UPDRS) mention speed, so some agreement between speed and label is expected by construction. The item behind each cohort's labels is not settled, and the integer labels are pooled as released.
- **Speed proxy.** Units are those of the files and are not verified as metres. The proxy divides a smoothed path length by total walk time, which introduces a bias tied to walk length. It was kept as specified.
- **Scope.** The extended code includes sequence, graph and residual kernels. CPU fabricated tests exercise the learned kernels, while CUDA CLI scoring remains untested on the verification host. No real-data run of the new portable layout has been performed. Follow-ups are exploratory, with unscored and non-nested branches explicitly retained.
- **Untrusted pickles.** The dataset files are pickles. They are read after an opcode scan through a restricted unpickler, which reduces the risk but does not make hostile pickles safe. Use the pinned files, keep `python -I`, and do not run scripts from inside the data folder.

## Licence and citation

The original code is released under the [MIT License](LICENSE). Parts derived from MotionBERT stay under the Apache License 2.0, and the vendored MoMask files keep their own notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No licence here covers CARE-PD or any other data.

To cite this software, use [CITATION.cff](CITATION.cff). If you use CARE-PD, its terms require citing the database (Adeli et al., *CARE-PD: A Multi-Site Anonymized Clinical Dataset for Parkinson's Disease Gait Assessment*, NeurIPS 2025) and the original paper for each cohort you use.

Parts of this code and documentation were written with an LLM coding agent, as the commit metadata records.

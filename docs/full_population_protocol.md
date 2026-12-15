# Full-population extension (B1, B2)

`scripts/care_pd/run_full_population.py` scores earlier three-grade predictors on every labelled walk, grade 3
included. It is an exploratory, non-clinical local rerun on your own licensed copy of CARE-PD. It runs on CPU only.

The earlier analyses (tuning, descriptors, sequence) trained and scored on the walks with grades 0-2 (T3). The
benchmark convention scores all labelled walks (T4), so T4 adds the grade-3 walks. This extension fits every arm
again exactly as recorded, checks the refit against the stored T3 predictions, and only then predicts the grade-3
walks with the same fitted models. A grade-3 walk never enters a training, scaling, imputation, transform-fit or
selection step, and the models cannot output grade 3. This is not four-grade training: grade-3 recall is zero by
construction.

## Commands

    python -I scripts/care_pd/run_full_population.py audit --data-dir DATA --out-dir OUT [--network-module M08=FILE --accept-third-party-terms]
    python -I scripts/care_pd/run_full_population.py b1 --data-dir DATA --out-dir OUT --smpl SMPL_NEUTRAL.npz --accept-third-party-terms
    python -I scripts/care_pd/run_full_population.py b2 --data-dir DATA --out-dir OUT --smpl SMPL_NEUTRAL.npz --network-module M08=FILE --accept-third-party-terms
    python -I scripts/care_pd/run_full_population.py score --data-dir DATA --out-dir OUT [--give-up b2]

`OUT` must already hold your completed results of `run_p0.py`, `run_p1.py`, `run_benchmark.py`, `run_tuning.py`
(through `score`) and `run_biomech.py` (through `select`). b1 reads only the speed and P1-arm records of your tuning
run. b2 also needs the MultiROCKET records of the tuning run, `run_sequence.py comparators` and
`run_sequence.py multirocket`.

- `audit` checks every input and writes nothing. It can run at any time. It checks the b2 inputs only when you pass
  `--network-module M08=FILE`.
- b1 and b2 each run once.
- `score` runs once, after b1 and b2. It stops if a file that b1 or b2 read, your P1 output or the data has changed
  since then.
- If you did not run b2, pass `--give-up b2` to `score`; the b2 rows are then reported as not run. The option is refused
  once b2 has run.

This port was tested on fabricated data only. It has not been run on the real files.

`--network-module M08=FILE` is your own MultiROCKET transform file, the same one that your sequence and tuning runs
used. It is executed, so use only a file you trust. The transform is not distributed here (see
`THIRD_PARTY_NOTICES.md` and `docs/sequence_protocol.md`). This repository holds only the parts around it: window
averaging, the scaled class-balanced ridge, the stacker and the scoring.

Exit codes: 0 complete, 2 usage, 10 step already completed, 20 an input, terms, parity or fit check failed.

## What is fixed

Everything except the scoring population follows the analysis that recorded each arm:

- training on T3 rows only, with source-only preprocessing and selection;
- the leave-one-cohort-out split (outer fold = held-out cohort, in the order 3DGait, BMCLab, PD-GaM, T-SDU-PD);
- the recorded per-fold choices: learner, ridge strength, generator pick, fusion learner and stacker. Each is read
  from your own records, and none is a constant of this repository;
- the original fit call: one fit per fold, the original evaluation rows predicted in the original call shape, and
  the grade-3 walks predicted in a separate call on the same fitted objects;
- metrics on all labelled walks, with every cross-cohort value an equal-cohort mean:
  - OFF: official F1 over grades 0-2;
  - UNI: official F1 over all labels;
  - FIX: fixed four-grade F1. It equals 0.75 x OFF for a three-grade predictor, and this is checked;
  - LEG: legacy P1 macro-F1;
  - BA, QWK and MAE;
  - S0-S3: per-grade sensitivities, averaged over the cohorts that contain the grade;
- the participant-cluster bootstrap of the benchmark: 50,000 draws (seed 20261205 + cohort index), shared by every
  arm, so that every difference is paired;
- seven primary OFF differences at the Bonferroni level 100 x (1 - 0.05/7) % ≈ 99.29%, and five descriptive
  differences at 95%. The verdict of a primary difference:
  - DECREMENT_DETECTED if the upper bound is below 0;
  - INCREMENT_DETECTED if the lower bound is above 0;
  - NO_DETECTED_DIFFERENCE otherwise.

  The Bonferroni level stays at seven even when a row cannot be produced.

A tuning record prints each ridge strength rounded to four decimals. The tuning analysis fitted the exact value, and
so does this refit: it uses the single value of the unit's alpha list that the record names. A key that names no value
or two values stops the step. The original private implementation of this extension passed the rounded key itself as
the ridge strength. Where a recorded key is not exact at four decimals, this port therefore differs from that
implementation and follows the tuning analysis.

## Arms and rows

| arm | step | what is fitted again | stored predictions checked |
|---|---|---|---|
| S.REF, S.TUNED | b1 | speed, recorded learner (P1 grid; twelve-learner grid) | tuning `R3.base` |
| KS.REF, PS.REF | b1 | speed + kinematic or pose statistics, P1 grid | tuning `R3.base` |
| biomech.B, biomech.S+B, biomech.S+KS | b1 | descriptors, speed + descriptors, speed + kinematics; twelve-learner grid | descriptor `R3` |
| sequence.M08, sequence.M08+S | b2 | MultiROCKET s1_L64 (transform seed 20261201) alone (raw scores) and fused with speed | sequence `m08/s1_L64_o*` |
| tuning.M08.E.REF, E.TUNED, F.REF, F.TUNED | b2 | tuning MultiROCKET units, stand-alone (E) and fused with speed (F) | tuning `R3.M08` |

| row | arm minus comparator | role |
|---|---|---|
| KS.REF | KS.REF - S.REF | primary |
| PS.REF | PS.REF - S.REF | primary |
| biomech.S+KS | biomech.S+KS - S.TUNED | primary |
| biomech.S+B | biomech.S+B - S.TUNED | primary |
| sequence.M08+S | sequence.M08+S - S.REF | primary |
| tuning.M08.F.REF | tuning.M08.F.REF - S.REF | primary |
| tuning.M08.F.TUNED | tuning.M08.F.TUNED - S.TUNED | primary |
| biomech.B | biomech.B - S.TUNED | descriptive |
| biomech.S+B.vs_S.REF | biomech.S+B - S.REF | descriptive |
| sequence.M08 | sequence.M08 - S.REF | descriptive |
| tuning.M08.E.REF | tuning.M08.E.REF - S.REF | descriptive |
| tuning.M08.E.TUNED | tuning.M08.E.TUNED - S.TUNED | descriptive |
| S.REF, S.TUNED | levels only | comparators |

A comparator is matched only if the analyses agree on it:

- the sequence speed comparator equals S.REF;
- the sequence fusion learners equal the S.REF choices;
- the descriptor analysis's S.REF, S and S+KS.REF arms equal S.REF, S.TUNED and KS.REF (same predictions and the
  same choices).

If one of these checks fails, the rows that need it are reported as COMPARATOR_NOT_MATCHED. A failed descriptor check
withholds every descriptor row that uses the arm, even where the row's comparator is another arm. This is stricter than
the comparison needs. Before `score`, S.REF on every labelled walk must also equal the A0 replay of your benchmark;
otherwise `score` stops.

## Parity and failure

Each arm is checked fold by fold against the stored T3 predictions of its analysis:

- every stored entry must agree to 1e-9 (probabilities, or raw ridge scores for MultiROCKET alone);
- the hard decisions must be identical (argmax, ties to the lowest grade);
- bitwise equality is recorded.

An arm that fails keeps no output: its grade-3 predictions are discarded unread, and its rows are reported as
PARITY_FAIL_NOT_PRODUCED. The other arms continue. The tolerance is never relaxed. Feature parity of the descriptors
on T3 is checked before the descriptor arms. A changed or missing upstream file, another data identity, or another P1
output stops the step.

## Coverage limits

- P1 arms K, P, KS, PS and D: P1 stores aggregates only, so a refit could not be checked against walk-level
  predictions. KS and PS are covered through the tuning analysis; K alone and P alone are not covered.
- The other MultiROCKET settings (s1_L35, s2_L64, s3_L64) are not covered, nor are tuning records that use another
  transform seed or the column-subset output.
- B3 is not covered: the network families M02, M04, M05a and M05aF need a GPU, and this extension is CPU-only. B3 was
  not run in the original analysis either.
- In the original private implementation of this extension, two stand-alone MultiROCKET refits of the tuning
  analysis (tuning.M08.E.REF and tuning.M08.E.TUNED) did not pass parity and were not reported. So these two rows have
  no reported counterpart. That implementation used the rounded ridge keys (see "What is fixed"); this port uses
  the exact values. This code makes no assumption about the outcome on your data: every arm is checked and reported
  as it comes out.

## Outputs and privacy

Restricted outputs go to `OUT/restricted/full_population/`. These are owner-only files that are never replaced:

- `b1.json` and `b1.npz`, `b2.json` and `b2.npz`: parity per arm and fold, and the T3 and grade-3 outputs of the
  arms that passed;
- `score/scored.json`: the one-time marker;
- `score/result.json`: every level, per-cohort value and interval.

The summary `OUT/full_population.json` holds the statuses, parity flags, verdicts and the primary OFF differences
(two decimals). It is written for its owner only (mode 0600). These outputs are not privacy clearance:

- Few participants hold grade 3.
- On all walks, OFF counts every grade-3 walk predicted as 0-2 as a false positive, so even the primary differences
  depend on those few walks.
- Per-cohort values, levels, sensitivities and confusions can reveal small groups.

No privacy review is part of this code. Review every value under your data-use terms before you share it.

This code imports no torch, CUDA or other GPU library. Your M08 file is your own code. The entry point hides every GPU
for the whole process (`CUDA_VISIBLE_DEVICES` is set to empty). The tests run the steps in a process in which torch
cannot be imported.

# Four-grade benchmark comparison (speed only)

`run_benchmark.py` evaluates one-number speed models with leave-one-cohort-out (LOCO) testing under the F1 convention of the CARE-PD benchmark and, separately, under the P0/P1 convention. It adds no pose input. It needs your own completed `run_p0.py` and `run_p1.py` results.

```bash
python -I scripts/care_pd/run_benchmark.py --data-dir /path/to/care_pd --out-dir /path/to/results
```

## Two arms

| Arm | Training rows | Outputs | Inner objective |
|---|---|---|---|
| `A0_P1_REPLAY` | source rows of grades 0–2, as in P1 | 3 | legacy P1 macro-F1 on rows of grades 0–2 |
| `A1_G3IN_OFFICIAL` | all labelled source rows, grades 0–3 | 4 | official F1 on all labelled rows |

Both use the six P1 candidates, the same class balance, a scaler fitted on training rows, and an inner leave-one-source-cohort-out loop. The selected candidate is refitted on the three source cohorts. A grade that is absent from a training set has probability 0.

## F1 conventions are not interchangeable

Each convention is a separate function and answers a different question. The first five are in `benchmark_metrics.py`. The last one is used only by the [ordinal searches](ordinal_protocol.md), and the benchmark does not report it. Never compare a value of one convention with a value of another.

| Name | Rows scored | Grades averaged |
|---|---|---|
| Legacy (P0/P1) | true grades 0–2 | fixed 0, 1, 2; an absent grade scores 0 |
| Filtered | true grades 0–2 | those of 0–2 that occur among the true grades |
| Official | **all** labelled rows | those of 0–2 that occur among the true grades. A grade-3 walk predicted as 0–2 is a false positive |
| Union | all labelled rows | every grade that occurs among true or predicted grades |
| True-present 0–3 | all labelled rows | those of 0–3 that occur among the true grades |
| Fixed 0–3 | all labelled rows | all four; an absent grade scores 0 |

The official convention follows the evaluation code of `TaatiTeam/CARE-PD` at commit `9bc22b0`. The result also holds the filtered F1 after predictions of grade 3 are counted as grade 2 (`filtered_remap_f1_012`). Training on four grades (`A1`) and scoring only rows of grades 0–2 are two separate choices: a four-grade model that is scored on filtered rows is still a four-grade model.

Balanced accuracy, quadratic weighted kappa (QWK), ordinal mean absolute error (MAE, lower is better) and per-grade sensitivity are reported next to F1. The contrasts are raw differences `A1 − A0`, so a negative MAE difference is an improvement. No probabilistic metric is computed here.

## Order and safeguards

1. Held-out labels are overwritten before a fold function sees them. A second fit with random held-out labels must give bit-identical predictions, inner scores and selections.
2. All held-out predictions are sealed on disk with their SHA-256. Nothing is sealed if a check fails.
3. Scoring verifies the seal from disk and writes a one-time marker before the first metric. A second scoring is refused. This also holds if the computer stops between the marker and the result file: the sealed predictions are still there, but no command scores them again.
4. `A0` must first reproduce your own P1 speed result (selected candidate, metrics and confusion counts per cohort). Otherwise no new value is computed.
5. Uncertainty: 50,000 participant draws within each cohort, shared by both arms. The main summary is the mean over the four cohorts with equal weight. The two contrasts `A1 − A0` (official, filtered) form one Bonferroni family.

Use `--stage fit` and `--stage score` to run the two halves separately.

## Output

`<out-dir>/benchmark.json` holds equal-cohort values with three decimals. `<out-dir>/restricted/benchmark/` holds sealed row-level predictions and the full result with per-cohort values. Files there are readable by you only. **Do not share them.** Published values in the literature that were computed with other splits, inputs or grade sets are not matched comparators of these arms, and this repository contains none of them.

To compute the remaining manuscript-table cells from the already-sealed benchmark predictions — fixed logistic regression (`LR_C1`), `r1c` source-estimated cutpoints on all labelled walks and on grades 0–2, and direct fixed-label 0–3 F1 and per-grade sensitivities for `A1` — run `scripts/care_pd/run_table_completion.py` after `run_followup.py r1c` and `run_benchmark.py`. It does not alter `benchmark.json` and keeps the four historical draw families separate; see [docs/reproduction_guide.md](reproduction_guide.md).

Exit codes: 0 complete, 2 usage, 10 stage already completed, 20 an input, parity or fit check failed.

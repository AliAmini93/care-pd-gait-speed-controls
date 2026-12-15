# Ordinal searches on speed (four grades)

Three nested searches ask whether ordinal models, cutpoints, calibration or other objectives improve grading from speed alone. All are exploratory: the cohorts had been examined before. Run [the benchmark](benchmark_protocol.md) first. Metric names are defined there.

```bash
python -I scripts/care_pd/run_ordinal.py search1        --data-dir /path/to/care_pd --out-dir /path/to/results --workers 4
python -I scripts/care_pd/run_ordinal.py search2        --data-dir /path/to/care_pd --out-dir /path/to/results --workers 4
python -I scripts/care_pd/run_ordinal.py multiobjective --data-dir /path/to/care_pd --out-dir /path/to/results --workers 4
```

`search1` and `search2` were designed independently of each other and are kept as two separate implementations. `multiobjective` needs `search1`, because it replays it as a comparator.

## Common design

- **Nesting.** Four outer LOCO folds. Inside each, every recipe is scored by leave-one-source-cohort-out. Weighting, cross-fitting, calibration and cutpoint search use training rows only, and never the inner validation cohort that they predict.
- **Firewall.** Held-out labels are replaced before any fold function runs. The fit receipt repeats each fold with random held-out labels, and `search2` and `multiobjective` also with changed held-out features. Source-side results must be bit-identical.
- **Anchor.** The six P1 configurations with the official objective must reproduce your own benchmark result before a new value is computed.
- **Grade-3 rule.** A recipe that never predicts grade 3 on its own training rows can be excluded. The exact rule differs between the searches (next table). It never reads a held-out row.
- **One-time score.** Predictions are sealed, verified from disk and scored once.
- **Uncertainty.** 50,000 shared participant draws within cohort; equal-cohort mean; refitting is not resampled.

| | Search I | Search II | Multi-objective |
|---|---|---|---|
| Training sets that are checked | the inner ones and the final one | the final one | the inner ones and the final one |
| A recipe passes a training set when | grade 3 is absent, or a row of grade 3 is predicted as 3 | grade 3 is absent, or any row is predicted as 3 | for **every** present grade, a row of that grade is predicted correctly |
| Exempt | nothing | the six P1 configurations | nothing |
| If no recipe passes | the rule is dropped for that fold, and this is recorded | cannot happen, because every pool holds the P1 configurations | the anchor's choice is used, and this is recorded |
| Sign of a contrast for MAE | raw difference: negative is better | raw difference: negative is better | improvement: positive is better |

## Search I: 36 recipes, nine selectors

| Selector | Pool and objective |
|---|---|
| `A1_ANCHOR` | six P1 configurations, official F1 |
| `F1_CONTROL` | the same six, union F1, grade-3 rule (changes the objective and adds the rule, not the models) |
| `PRIMARY` | all 36 recipes, union F1, grade-3 rule |
| `PRIMARY_NO_FILTER` | as `PRIMARY` without the grade-3 rule |
| `ABL_F1X` | the six P1 configurations and two random forests with larger leaves |
| `ABL_ORD`, `ABL_CUT`, `ABL_CAL`, `ABL_F5` | one family each: proportional odds and Frank–Hall; raw-speed cutpoints; ordered decisions and calibration; site balance and combinations |

The three-member family is Bonferroni-adjusted: D1 = `PRIMARY` − anchor, D2 = `PRIMARY` − `F1_CONTROL`, D3 = `F1_CONTROL` − anchor. The verdict uses D1 (practical margin 0.03 and a lower bound above 0) and a non-inferiority check on the official F1. D2 does not change the verdict. It decides only whether a gain is attributed to the new techniques or to the changed objective.

In the result, `legacy_filtered_f1_012_rows012` is the **legacy** P0/P1 macro-F1, not the filtered F1 of the benchmark table.

## Search II: 36 recipes, seven selectors

Anchor, objective-only control, the full pool, and four subsets that each add one group to the six P1 configurations: weighting, ordinal models, decision and calibration, ordinal models with calibration. Blocks: tempered and cohort-balanced weights; cumulative-link logit and Frank–Hall models; expected-grade and median decisions; temperature, class multipliers and ordered thresholds tuned on source out-of-fold predictions; ordered raw-speed cutpoints. Ties prefer lower complexity, then the earlier recipe. The family C1–C3 is Bonferroni-adjusted. The verdict also requires that, in every cohort that holds grade 3, at least one walk of grade 3 is predicted correctly.

## Multi-objective search: two tasks, six objectives

`T3` trains and predicts grades 0–2 (37 recipes) and is scored on rows of grades 0–2. `T4` trains and predicts grades 0–3 (38 recipes) and is scored on all labelled rows. They are separate tasks.

| Objective | Selects for |
|---|---|
| O1 | macro-F1 (T3 legacy, T4 union) |
| O2 | QWK |
| O3 | ordinal MAE |
| O4 | balanced accuracy |
| O5 | worst-class sensitivity |
| O6 | a bounded mean of all five, after non-inferiority guards and a Pareto step |
| O1F | fixed-label F1, T4 only, diagnostic |

Each objective has a full selector and a control limited to the six P1 configurations. O1–O6 also have one ablation per recipe family. Families: 24 primary contrasts; guard bounds with the contrasts against search I; O6 components. Improvement is positive for every contrast, including MAE. Some recipes repeat a recipe of search I; the registry marks them, and the fit receipt requires bit-identical output.

## Entries that are not deployable models

- **Oracle rows** fit cutpoints to the held-out cohort's own labels. They are in-sample capacity diagnostics. No selector can read them.
- **The per-recipe table** of search II lists all 36 recipes after scoring. Choosing its best row would be a choice made on the test data. No command does this.

Both appear only in the restricted result, never in the summary.

## Probabilities

All three searches report the Brier score and the ranked probability score. Search II and the multi-objective search also report the negative log-likelihood. The cutpoint recipes of search I and of the multi-objective search output one-hot vectors, so their probability scores describe hard decisions, not calibration. The two raw-speed threshold recipes of search II output graded probabilities.

## Difference from the original run

Search II originally drew the random labels of its mutation receipt from one generator in fold order. Here each fold has its own seed, so that folds can run in parallel. This affects the receipt only, never a fitted model, a selection or a score.

## Output

The layout and the exit codes are the same as for the benchmark. Few participants hold grade 3. Therefore the summaries leave out the values that are about grade 3 alone, or can be equal to such a value: grade-3 sensitivity and F1, the share of all walks predicted as grade 3, worst-class sensitivity and the O6 utility of task `T4` with their contrasts and decisions, and the separate grade-3 conditions of a verdict. They are in the restricted result.

**This is not a disclosure review.** A verdict still depends on all of its conditions, including the one on grade 3. Averages over four grades next to values for grades 0–2 also let a reader calculate the average grade-3 value closely. Treat a summary as restricted until you have reviewed it.

If a fit was interrupted, the next call says so. Nothing was scored at that point: delete the folder that the message names, then run the command again.

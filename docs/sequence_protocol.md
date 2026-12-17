# Sequence models, bounded tuning and biomechanical descriptors

Three exploratory analyses ask whether pose carries information about the gait grade beyond walking speed. All use grades 0–2, the same eligible walks as P1, and participant-cluster bootstrap intervals with equal cohort weight.

| Command | Question |
|---|---|
| `run_sequence.py` | Do four sequence families, alone or fused with speed, improve on speed (LOCO)? |
| `run_tuning.py` | Does a bounded, source-only search change that answer within cohort (R1), pooled (R2) or LOCO (R3)? |
| `run_biomech.py` | Do 25 candidate biomechanical descriptors improve on speed with the same candidate grid (R1–R3)? |

`run_full_population.py` scores thirteen of their three-grade arms on all labelled walks, grade 3 included, after a refit that must reproduce the stored predictions; see [full_population_protocol.md](full_population_protocol.md).

**What is not here.** Two networks, one window transform and three third-party files are not distributed (next section). **None of these commands has been run on the real files in this layout.**

## Families and third-party material

| Id | Family | Code here | You supply |
|---|---|---|---|
| M02 | CTR-GCN | no | a network module |
| M04 | SkateFormer | no | a network module |
| M05a | MotionBERT, fine-tuned | yes, derived from Apache-2.0 code | pretrained checkpoint, 17-joint regressor |
| M05aF | MotionBERT, frozen backbone with a trained head | yes, as above | as above |
| M08 | MultiROCKET with a ridge classifier | classifier and fusion only | a transform module |
| – | Biomechanical descriptors | yes | – |

Every family also needs the SMPL neutral body model.

- **CTR-GCN** is published under CC BY-NC 4.0, which is not compatible with the MIT licence of this repository.
- **SkateFormer** carries an MIT licence file, while its README limits use to research and education. The statements conflict, so its code is left out.
- **MultiROCKET**: the authors' code is under the GNU GPL version 3. It is not established that the transform used in the original analysis can be released under the MIT licence of this repository, so the transform is left out.
- **SMPL**, the **17-joint regressor** and the **MotionBERT checkpoint** are covered by their own terms. The checkpoint authors publish it with an Apache-2.0 licence file, which does not address the terms of the motion datasets it was trained on. For the regressor file, the original author and terms are not stated where it is published. Nothing here grants you rights to these files, and no command downloads them.

A run without these items stops with a clear message. Families that you did not train are reported as incomplete, and the number of slots in each multiplicity family does not shrink. **The full four-family comparison cannot be reproduced from this repository alone.**

| File | Option | SHA-256 |
|---|---|---|
| `SMPL_NEUTRAL.npz` | `--smpl` | `064ec8db4c29c13a5d5680effd378d0080a52702978272edae08854320455f2e` |
| `J_regressor_h36m_correct.npy` | `--h36m-regressor` | `1835d64133d5f66bd80a814ab1c1dc0900ef01950f568320acf5f9390c1f2c8c` |
| `MB_release/latest_epoch.bin` | `--motionbert-checkpoint` | `02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8` |

A file is opened only after you pass `--accept-third-party-terms` and its hash matches. With that flag you state that you hold the rights to use the file.

### Module interface

Pass `--network-module M02=/path/file.py`, `M04=/path/file.py` or `M08=/path/file.py`; repeat the option for more than one family. The file is **executed**, so use only a file you trust. Keep it outside this repository, and keep all its code in this one file: only this file is hashed, so a change in a helper file would not be noticed. Passing it needs `--accept-third-party-terms`. For M02 and M04 it must define

```python
def build(**options):      # returns a torch.nn.Module
    ...
# module.forward(x, mask): x float32 (N, 3, 64, 24) in SMPL joint order, mask bool (N, 64) -> logits (N, 3)
```

Padded frames have `mask == False`; the network must ignore them. `build()` without options must return the reference network. The tuning analysis passes extra options:

| Family | Reference settings used in the original analysis | Options |
|---|---|---|
| M02 | ten blocks, widths 64–128–256, strides 2 at blocks 5 and 8, three adjacency subsets, kernel 5 with dilations 1 and 2, no dropout | `base` (width of the first block) |
| M04 | depths 2–2–2–2, channels 96–192–192–192, 32 heads, kernel 7, partition sizes 8×8, 8×12, 8×8, 8×12 | `attn_drop` (0.5), `drop_path` (0.2) |

For M08 the file must define

```python
def build(seed, L):        # returns an object with fit() and transform()
    ...
# obj.fit(train_windows, run_seed): list with one float array (n_windows, 69, L) per training walk
# obj.transform(X): float64 X (n, 69, L) -> finite features (n, F), with the same F in every call
```

`fit` must use only the windows it is given, because they are the only training data of that unit. They are read-only. `seed` fixes the structure of the transform, and `run_seed` the training examples from which it takes its biases. Both must give the same result every time. The reference settings of the original analysis: 84 kernels of length 9, at most 32 dilations per kernel, random channel subsets, biases from training examples drawn with equal weight per walk, four pooling statistics, about 50,000 features in total, and separate fits for the series and its first difference. The code here averages the window features of a walk, standardises them on the training walks, fits a class-balanced ridge classifier and does the selection and fusion.

The hash of your module is part of the identity of every stored unit. A different implementation gives different numbers. The summary lists the hash of every module file that you passed, also for a family that was given up.

The verified upstream repositories are `https://github.com/Uason-Chen/CTR-GCN` (`M02`), `https://github.com/KAIST-VICLab/SkateFormer` (`M04`) and `https://github.com/ChangWeiTan/MultiRocket` (`M08`), under the licences noted in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). A generic upstream installation does not match the interface above or reproduce the original numbers because the original adapter and transform files are not distributed. For the full `SMPL_PARENTS` array, `69`-channel layout, window stride (`L // 2`), and for computing the paired `S0` and `S2` contrasts omitted from `tuning_score.CON_METRICS` (`run_table_completion.py --include-tuning-deltas`), see [docs/reproduction_guide.md](reproduction_guide.md).

## Inputs

Pose rotations are resampled to 30 Hz and passed through neutral-template forward kinematics (beta = 0, root-centred). Recorded translation is not used by any pose model. Windows have 64 frames with stride 32 and the window heading removed. Graph networks use four streams (joint, bone and their motion). MotionBERT uses 17 joints in one fixed orthographic view. MultiROCKET uses 23 root-relative trajectories. Biomechanical descriptors use the whole walk.

## Sequence analysis (`run_sequence.py`)

```bash
python -I scripts/care_pd/run_sequence.py comparators --data-dir DATA --out-dir OUT
python -I scripts/care_pd/run_sequence.py multirocket --data-dir DATA --out-dir OUT --smpl SMPL_NEUTRAL.npz --network-module M08=/path/file.py --accept-third-party-terms
python -I scripts/care_pd/run_sequence.py train --family M05a --data-dir DATA --out-dir OUT --smpl ... --h36m-regressor ... --motionbert-checkpoint ... --accept-third-party-terms
python -I scripts/care_pd/run_sequence.py score --give-up M02 M04 --network-module M08=/path/file.py --accept-third-party-terms --data-dir DATA --out-dir OUT
```

`score` runs once (see step 3 of the [benchmark safeguards](benchmark_protocol.md#order-and-safeguards)), so it first checks what it will score. It stops, and the one-time score stays available, unless each of M02, M04, M05a and M08 is either complete and verified or named in `--give-up`.

- A family that is given up is reported as `INCOMPLETE`. For M08, settings that are complete are still scored.
- A complete family cannot be given up, so no finished result is dropped.
- Pass the same `--network-module` options and `--accept-third-party-terms` to `score` for each of M02, M04 and M08 that you ran. The hash of your file is part of each stored unit.
- `comparators` refits the P1 arms and checks the three main ones (`S`, `PS`, `KS`) against your P1 output. The stored comparators belong to that output. If your P1 output changes, `score` stops, and you run `comparators` again. If its selected learners changed, the stored M08 folds are refused too: delete them and repeat `multirocket`.
- A damaged stored record gives exit code 20 and names the file. Delete its `.npz` and `.json` file and repeat the step that wrote it.

The analysis:

- **Training.** Three seeds, 60 epochs, one random crop per walk and epoch, class weights. M02: SGD 0.1, batch 64. M04: AdamW 1e-3, batch 64, label smoothing 0.1. M05a: AdamW 1e-4 for the backbone and 1e-3 for the head, batch 32.
- **Selection.** The snapshot (every 6 epochs) or the ridge strength is chosen by the inner leave-one-source-cohort-out loop. Every decision uses source grades only.
- **Fusion.** Speed plus out-of-fold pose probabilities. The stacker is the learner that **your own P1 output** selected for speed in that fold. Logistic stacking is a sensitivity arm.
- **MultiROCKET** (with your transform) is primary at window 64 with seed 1; window 35 and two further seeds are sensitivity settings.
- **Controls.** Speed with the P1 selection, speed with logistic regression, and speed plus three noise columns, which has the same number of inputs as a fusion.
- **Primary family.** Fusion minus speed, macro-F1, one slot for each of eight planned methods. Four of them were never trained. They stay in the divisor as `NOT_RUN`, so every interval is two-sided 99.375%, from 50,000 shared draws. All other intervals, including native pose models minus speed, are descriptive at 95%.

## Bounded tuning (`run_tuning.py`)

Steps in order: `prepare`, `cpu_tab`, `m08`, `fbp`, `ref`, `screen`, `confirm`, `expand`, `confirm`, `final`, `readout`, `score`. `prepare --families` fixes the families of the run once. Step `ref` trains the reference recipes that this analysis needs in addition to your completed sequence store, from which it reads part of the LOCO reference models.

- **Regimes.** R1: participant folds within one cohort. R2: the same folds, cohorts pooled. R3: LOCO. The number of folds is the first of 5 and 3 that can be built and that leaves all three grades in every within-cohort training set. If neither does, the first that can be built is used and this is recorded. The folds are stratified by grade. These two steps read the grades of all walks, including walks that are held out later. This is the only use of held-out grades in this analysis before scoring, and performance is not used.
- **Search.** At most six candidates per family, fixed in `tuning_manifest.py` before training. M02, M04 and M05a use a staged rule: a candidate must gain 0.01 inner macro-F1 in a one-seed screen, then again with two seeds, each with a gain above 0. Otherwise the reference recipe (`REF`) is kept as `TUNED`. M05aF and M08 are cheap enough to fit every candidate, so they take the candidate with the best inner macro-F1, without a margin.
- **Isolation.** A decision for an outer block uses only models that excluded the block, and grades in which it is masked.
- **Primary family D1.** Fused minus matched speed, three regimes × four families × (reference, tuned) = 24 slots with Bonferroni intervals.
- **Your modules.** Step `m08` needs the M08 module, and the network steps need the modules of their families. `readout` and `score` need the module of every adapter family in the run. A module that cannot be loaded or built, or that returns a wrong shape, stops the step and is not counted as a failed unit. The same holds for an error or a missing value from the M08 module. During the training of a network in `run_tuning.py`, a `RuntimeError`, a `ValueError` or a missing value counts as a failed unit. Any other error there, and every error during training in `run_sequence.py`, ends the command with the Python error. The unit is not stored and not counted, and you can repeat the step.
- **Damaged or missing units.** A stored model output is used only if its hash and identity match. A damaged file gives exit code 20 and is named in the message. Delete it, with its `.npz` or `.json` partner, and repeat the step that wrote it: `prepare` for `manifest.json` and the two files in `splits/`. `manifest.json` must stay as `prepare` wrote it: an edited file is refused. `score` stops before the one-time marker if a step is not finished or a unit does not verify. A unit that failed twice with the same code and module counts as finished. A candidate with such a unit is left out of the selection. If an arm cannot do without the unit, the arm is reported as unavailable, with the reason.
- **Repeating a step.** Finished units are kept, so you can repeat an interrupted step. A step with nothing left to do ends with exit code 0.
- **Cost.** The complete plan holds thousands of units, including several hundred network trainings. Use `prepare --families` to leave out families that you do not need.
- **Reduced budget.** Final arms use one seed and one stream per network (two seeds for M05aF). They are not replicas of the sequence ensembles.
- **Saturation readout.** A fixed rule over source-only decisions. "Saturation" refers to this bounded search, not to the best possible model.

## Biomechanical descriptors (`run_biomech.py`)

Steps: `features` (needs `--smpl`), `select`, `score`.

Twenty-five candidates in four families: geometry (G), relative rotations (R), covariance structure (C), timing and regularity (T). Heel strikes and contacts are not detected. A candidate is excluded if it is missing in more than 30% of the walks of any cohort or has no variation. That rule was fixed before any grade was read. It uses no grade, but it looks at the descriptors of all four cohorts, including those that are held out later. A further smoothness descriptor was rejected earlier, on synthetic signals, and is not included.

Speed (`S`), descriptors (`B`) and both (`S+B`) get the same twelve-candidate grid and the same nested selection. `S+KS` adds the 21 kinematic summaries of P1 to speed. `S.REF` and `S+KS.REF` use the six P1 candidates only. The `S+B-G` … `S+B-T` arms leave one family out (R3). Primary family: `S+B − S` and `S+B − S.REF` at R3, two simultaneous intervals, margin 0.03.

A damaged or missing file gives exit code 20 and is named in the message. To repair a file in `sealed/` before the score, delete `sealed/seal_manifest.json` and repeat `select`. To repair a file in `features/`, delete `features/manifest.json` and `sealed/seal_manifest.json`, then repeat `features` and `select`.

Descriptors were designed after earlier analyses of the same cohorts, so this is not an independent test.

## Reading the outcome classes

The classes compare `A − B`. In the sequence and tuning results a positive difference is called `IMPROVEMENT` for **every** metric. For ordinal MAE a lower value is better, so read that class with the opposite sign.

## Determinism

Runs use 32-bit floats, deterministic PyTorch algorithms and fixed seeds. Synthetic tests run on the CPU. CUDA training was not tested in this layout, and bit-identical results across devices or library builds are not expected.

## Not run

2s-AGCN, HD-GCN, InceptionTime, PoseC3D, MotionBERT-Lite and a DSTformer trained from scratch were considered in the design but never trained. No code or result for them exists here.

## Output

`sequence.json`, `tuning.json` and `biomech.json` hold equal-cohort values, classes and status. They are not a disclosure review. `restricted/` holds row-level predictions, models' outputs and per-cohort values. **Do not share it.** Exit codes: 0 complete, 2 usage, 10 step already completed, 20 an input, terms, parity or fit check failed.

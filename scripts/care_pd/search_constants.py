"""Seeds and fixed settings shared by the benchmark and the ordinal searches.

These values were fixed before any held-out score of the original analyses. They are separate from the
P0/P1 seed (p0_core.SEED), which the P1 learner configurations keep using.
"""
from __future__ import annotations

SEED_BOOT = 20261205          # participant bootstrap: SEED_BOOT + cohort index, the same draws for every arm
N_BOOT = 50000
SEED_CROSSFIT = 20261206      # participant-grouped cross-fitting folds
SEED_BAG = 20261207           # participant-cluster bagged cutpoints
SEED_MUTATION = 20261208      # held-out label mutation receipt of search I
SEED_LABEL_MUT = 20261213     # held-out label mutation receipt of the multi-objective search
SEED_FEATURE_MUT = 20261214   # held-out feature mutation receipt of the multi-objective search
SMALL_CELL = 5                # grades held by fewer people than this are treated as small groups
PRACTICAL_MARGIN_F1_ALL = 0.030

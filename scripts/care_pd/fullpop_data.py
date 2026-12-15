"""Data of the full-population extension: the P1 table of every labelled walk (T4), the grade 0-2 rows of the
sequence content join (T3, the rows of every earlier analysis), the extra grade-3 walks, and label-free per-walk
inputs (MultiROCKET windows, biomechanical descriptors).

Grades are used for population masks and as training targets of T3 rows only. A grade-3 walk is never a training,
scaling, imputation, transform-fit or selection input; fullpop_fit refuses such a row in every training set.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fullpop_scope import FullPopError


@dataclass
class Data:
    t: dict                    # p1_core.build_table: every finite walk
    rows3: np.ndarray          # table rows of the grade 0-2 walks, in the order of the earlier analyses
    extra: np.ndarray          # table rows of the grade-3 walks
    digests: dict              # campaign: identity of T3 (sequence, tuning, biomech); table: identity of T4 (benchmark)
    win: dict = field(default_factory=dict)     # L -> list over table rows (None where not built)
    B: np.ndarray = None                        # (n_table, n_descriptors), NaN where not built

    @property
    def cohort3(self):
        return self.t["cohort"][self.rows3].astype(int)

    @property
    def y3(self):
        return self.t["label"][self.rows3].astype(int)

    @property
    def cohortx(self):
        return self.t["cohort"][self.extra].astype(int)


def stride(L):
    """Window stride of every MultiROCKET analysis: half the window (= sequence_units.M08_STRIDE; tuning Ctx.windows)."""
    return int(L) // 2


def load(data_dir, windows=(), b_features=False, progress=None):
    """Hash-verified pickles -> p1_core.build_table and its checks -> the sequence content join (identity of T3)."""
    import extension_context as E
    import p1_core as Q
    import sequence_units as U
    objs = E.load_objects(data_dir)
    t = Q.build_table(objs)
    Q.check_stops(t)
    E.check_totals(t)
    cd = U.build_campaign_data(objs, t, h36m=False, medication=False, kinematics=False)
    rows3 = np.asarray(cd.table_index)
    lab = t["label"]
    if not np.isin(lab, (0, 1, 2, 3)).all():
        raise FullPopError("LABEL_DOMAIN")
    if not np.array_equal(rows3, np.flatnonzero(np.isin(lab, (0, 1, 2)))):
        raise FullPopError("T3_JOIN")
    extra = np.flatnonzero(lab == 3)
    for k in ("speed", "kin", "pose"):
        if not np.isfinite(np.asarray(t[k], dtype=float)).all():
            raise FullPopError("NONFINITE_TABLE:" + k)
    d = Data(t, rows3, extra, {"campaign": cd.digest, "table": E.data_digest(t)})
    if windows or b_features:
        _walk_inputs(d, objs, tuple(sorted({int(L) for L in windows})), b_features, progress)
    del objs, cd
    return d


def _walk_inputs(d, objs, windows, b_features, progress):
    """One content-joined pass over the records in the p1_core.build_table order and finite filter (the join of
    sequence_units.build_campaign_data): cohort, grade, subject key, speed and duration must equal the table row."""
    import biomech_features as F
    import common as C
    import p0_core as P
    import sequence_kinematics as K
    import sequence_units as U
    t = d.t
    smpl = K.load_smpl()
    n = t["label"].size
    d.win = {L: [None] * n for L in windows}
    if b_features:
        d.B = np.full((n, len(F.NAMES)), np.nan)
    row, done = 0, 0
    for ci, name in enumerate(C.COHORTS):
        keymap = {}
        for key, rec in C.walks_of(objs[name]):
            pose, trans = C.read_arrays(rec)
            if not (np.isfinite(pose).all() and np.isfinite(trans).all()):
                continue
            if row >= n:
                raise FullPopError("ROW_ALIGNMENT_EXTRA")
            lab = C.read_label(rec["UPDRS_GAIT"])
            lab = -1 if lab is None else lab
            fps = C.read_fps(rec["fps"])
            s, dur = P.speed_and_duration(trans, fps)
            if int(t["cohort"][row]) != ci or int(t["label"][row]) != lab or t["speed"][row] != s \
                    or t["duration"][row] != dur:
                raise FullPopError("ROW_ALIGNMENT_CONTENT")
            if key in keymap and keymap[key] != int(t["subject"][row]):
                raise FullPopError("ROW_ALIGNMENT_SUBJECT")
            keymap.setdefault(key, int(t["subject"][row]))
            if lab in (0, 1, 2, 3):
                if abs(fps - U.NATIVE_FPS[ci]) > 1e-9:
                    raise FullPopError("FPS_NOT_LOCKED")
                if windows:
                    k = K.WalkKinematics(pose, fps, smpl, None, None)
                    for L in windows:
                        d.win[L][row] = K.multirocket_windows(k.P, k.root, L, stride(L))
                    del k
                if b_features:
                    d.B[row] = F.walk_features(np.asarray(pose, dtype=np.float64), float(fps), smpl["J0"])
                done += 1
                if progress and done % 500 == 0:
                    progress(done)
            row += 1
    if row != n or done != int(np.isin(t["label"], (0, 1, 2, 3)).sum()):
        raise FullPopError("ROW_ALIGNMENT_MISSING")


def r3_rows(cohort3, o):
    """Leave-one-cohort-out outer fold o: training rows = T3 rows of the other cohorts; evaluation rows = T3 rows of
    cohort o (ascending)."""
    return np.flatnonzero(cohort3 != o), np.flatnonzero(cohort3 == o)

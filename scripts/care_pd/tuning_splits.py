"""Participant folds and the three evaluation regimes, isolated from training and scoring.

Within each cohort, participants are assigned to K folds by StratifiedGroupKFold (groups = participants, stratified by
grade, one fixed seed). K is the first of (5, 3) that can be built and whose within-cohort outer training sets hold all
three grades. Both steps read the grades of every row, including rows that are held out later; this is the only use of
held-out grades in this analysis before scoring. Performance is never used. If no K keeps all grades, the first K that
can be built is used, and this is recorded.

Regimes: R1c<i> within cohort i, R2 pooled cohorts with the same folds, R3 leave one cohort out. A model is identified
by the set E of one, two or three blocks excluded from its training.
"""
from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass

import numpy as np

SPLIT_SEED = 20261202
K_PREFERRED = (5, 3)
ALGORITHM = ("per cohort: sklearn.model_selection.StratifiedGroupKFold(n_splits=K, shuffle=True, "
             "random_state=SPLIT_SEED + cohort_index).split(X, y=walk grades, groups=participants); "
             "fold index = order of the generated test folds")


def make_folds(cohort, subject, y, k, seed=SPLIT_SEED):
    from sklearn.model_selection import StratifiedGroupKFold
    cohort, subject, y = np.asarray(cohort), np.asarray(subject), np.asarray(y)
    fold = np.full(cohort.size, -1, dtype=np.int64)
    for c in np.unique(cohort):
        idx = np.flatnonzero(cohort == c)
        if np.unique(subject[idx]).size < k:
            raise ValueError("SPLIT_INFEASIBLE: fewer participants than folds")
        sg = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed + int(c))
        for j, (_, te) in enumerate(sg.split(np.zeros(idx.size), y[idx], groups=subject[idx])):
            fold[idx[te]] = j
    validate_folds(cohort, subject, fold, k)
    return fold


def validate_folds(cohort, subject, fold, k):
    cohort, subject, fold = np.asarray(cohort), np.asarray(subject), np.asarray(fold)
    if fold.shape != cohort.shape or (fold < 0).any() or (fold >= k).any():
        raise ValueError("SPLIT_INVALID: fold range")
    for s in np.unique(subject):
        m = subject == s
        if np.unique(fold[m]).size != 1 or np.unique(cohort[m]).size != 1:
            raise ValueError("SPLIT_INVALID: participant in two folds or cohorts")
    for c in np.unique(cohort):
        if np.unique(fold[cohort == c]).size != k:
            raise ValueError("SPLIT_INVALID: empty fold in a cohort")
    return True


def fold_digest(fold, data_digest, k, seed=SPLIT_SEED):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(fold), dtype="<i8").tobytes())
    h.update(f"|{data_digest}|{k}|{seed}".encode("ascii"))
    return h.hexdigest()


@dataclass(frozen=True)
class Regime:
    name: str
    rows: np.ndarray
    block: np.ndarray
    blocks: tuple

    def train_rows(self, E):
        return self.rows[~np.isin(self.block, list(E))]

    def eval_rows(self, E):
        return self.rows[np.isin(self.block, list(E))]

    def block_rows(self, b):
        return self.rows[self.block == b]

    def exclusions(self, level):
        return [tuple(c) for c in itertools.combinations(self.blocks, level)]


def build_regimes(cohort, fold, k, n_cohorts=4):
    cohort, fold = np.asarray(cohort), np.asarray(fold)
    allrows = np.arange(cohort.size)
    out = {}
    for c in range(n_cohorts):
        r = np.flatnonzero(cohort == c)
        out[f"R1c{c}"] = Regime(f"R1c{c}", r, fold[r].copy(), tuple(range(k)))
    out["R2"] = Regime("R2", allrows, fold.copy(), tuple(range(k)))
    out["R3"] = Regime("R3", allrows, cohort.astype(np.int64).copy(), tuple(range(n_cohorts)))
    return out


def cover_triples(blocks):
    """Deterministic pair-covering set of block triples (every block pair lies in at least one triple): greedy by
    the number of newly covered pairs, ties to the lexicographically first triple. 5 blocks -> 4 triples."""
    blocks = tuple(sorted(blocks))
    if len(blocks) < 3:
        return []
    allt = [tuple(c) for c in itertools.combinations(blocks, 3)]
    need = {tuple(c) for c in itertools.combinations(blocks, 2)}
    out = []
    while need:
        best = max(allt, key=lambda t: (len(need & set(itertools.combinations(t, 2))), [-x for x in t]))
        out.append(best)
        need -= set(itertools.combinations(best, 2))
    return sorted(out)


def split_paths(store_root):
    from pathlib import Path
    return Path(store_root) / "splits" / "folds.npz", Path(store_root) / "splits" / "manifest.json"


def load_frozen(store_root, data):
    """(fold, k, digest) of the frozen split; verified against the stored digest and the data identity."""
    import zipfile
    from sequence_store import CampaignError, read_object
    npz, js = split_paths(store_root)
    if not (npz.is_file() and js.is_file()):
        raise SystemExit("TUNING_REFUSED: splits not frozen (run the 'prepare' step first)")
    man = read_object(js, "splits/manifest.json", ("k", "seed", "digest", "data_digest"))
    try:
        with np.load(npz, allow_pickle=False) as z:
            fold = z["fold"].copy()
    except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile):
        raise CampaignError("STORE_RECORD_UNREADABLE:splits/folds.npz") from None
    if man["data_digest"] != data.digest or fold_digest(fold, data.digest, man["k"], man["seed"]) != man["digest"]:
        raise SystemExit("TUNING_REFUSED: frozen split does not verify")
    validate_folds(data.cohort, data.subject, fold, man["k"])
    return fold, int(man["k"]), man["digest"]


def regime_group(name):
    return "R1" if name.startswith("R1") else name


def ekey(E):
    return "x" + "_".join(str(int(b)) for b in sorted(E))


def validate_regimes(regimes, cohort, subject):
    """Every eligible row exactly once in an outer test block per regime group; participants never straddle a
    train/evaluation boundary; inner sets nested in outer training rows."""
    n = np.asarray(cohort).size
    subject = np.asarray(subject)
    for group in ("R1", "R2", "R3"):
        seen = np.zeros(n, dtype=int)
        for name, reg in regimes.items():
            if regime_group(name) != group:
                continue
            for o in reg.blocks:
                seen[reg.eval_rows((o,))] += 1
            for level in (1, 2, 3):
                if level >= len(reg.blocks):
                    continue
                for E in reg.exclusions(level):
                    tr, ev = reg.train_rows(E), reg.eval_rows(E)
                    if np.intersect1d(tr, ev).size or np.intersect1d(subject[tr], subject[ev]).size:
                        raise ValueError(f"REGIME_INVALID: overlap {name} {E}")
                    if tr.size + ev.size != reg.rows.size:
                        raise ValueError(f"REGIME_INVALID: coverage {name} {E}")
                    for o in E:
                        if np.setdiff1d(tr, reg.train_rows((o,))).size:
                            raise ValueError(f"REGIME_INVALID: nesting {name} {E}")
        if not (seen == 1).all():
            raise ValueError(f"REGIME_INVALID: outer coverage {group}")
    return True


def grade_support(regimes, y, subject, levels=(1, 2, 3)):
    """Per regime and level: the minimum, over training sets and grades, of (rows, distinct people) with that grade.
    `y` is the UNMASKED grade vector: call only from the isolated splitter."""
    y, subject = np.asarray(y), np.asarray(subject)
    out = {}
    for name, reg in regimes.items():
        d = {}
        for level in levels:
            if level >= len(reg.blocks):
                continue
            min_rows, min_people, n_missing = None, None, 0
            for E in reg.exclusions(level):
                tr = reg.train_rows(E)
                for g in (0, 1, 2):
                    m = tr[y[tr] == g]
                    nr, npe = int(m.size), int(np.unique(subject[m]).size)
                    n_missing += nr == 0
                    min_rows = nr if min_rows is None else min(min_rows, nr)
                    min_people = npe if min_people is None else min(min_people, npe)
            d[f"L{level}"] = {"n_training_sets": len(reg.exclusions(level)), "min_grade_rows": min_rows,
                              "min_grade_people": min_people, "n_training_sets_x_grades_absent": int(n_missing)}
        out[name] = d
    return out


def choose_k(cohort, subject, y, seed=SPLIT_SEED, candidates=K_PREFERRED):
    """Feasibility rule (grade support only, never performance): the first K in (5, 3) that can be constructed and
    whose every within-cohort OUTER training set (R1 level 1) contains all three grades. If no candidate satisfies
    the grade condition: the first constructible K, flagged (absent-grade handling of the manifest applies).
    Absent-grade cells of the nested (level 2 / level 3) training sets are reported, not used for the choice: K = 3
    cannot support level-3 nesting at all and has less grade support at every level."""
    notes, first_ok = [], None
    for k in candidates:
        try:
            fold = make_folds(cohort, subject, y, k, seed)
        except ValueError as e:
            notes.append({"k": int(k), "status": str(e)})
            continue
        regs = build_regimes(cohort, fold, k)
        sup = grade_support(regs, y, subject)
        absent = {lv: int(sum(sup[f"R1c{c}"].get(lv, {}).get("n_training_sets_x_grades_absent", 0)
                              for c in range(4))) for lv in ("L1", "L2", "L3")}
        notes.append({"k": int(k), "status": "constructed", "r1_absent_grade_cells_by_level": absent})
        if first_ok is None:
            first_ok = (k, fold)
        if absent["L1"] == 0:
            return k, fold, notes, True
    if first_ok is None:
        raise ValueError("SPLIT_INFEASIBLE")
    return first_ok[0], first_ok[1], notes, False

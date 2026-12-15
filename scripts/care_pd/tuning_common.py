"""Data access, label vault and hashing of the tuning analysis.

LabelVault.masked(rows) returns the grades with the given evaluation rows set to -1. Fitting, selection and fusion
code receives only such copies. Unmasked grades are released twice: once to the isolated fold constructor, and once to
the scorer for a seal that was verified from disk.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass

import numpy as np

import sequence_common as CM


COHORTS = ("3DGait", "BMCLab", "PD-GaM", "T-SDU-PD")
FAMILIES = ("M05a", "M02", "M04", "M08")
GPU_FAMILIES = ("M05a", "M02", "M04")


class TuningError(RuntimeError):
    pass


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    print(f"{utc()} {msg}", flush=True)


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def canonical_json(obj):
    return json.dumps(CM.jclean(obj), sort_keys=True, separators=(",", ":"), allow_nan=False)


def obj_digest(obj):
    return sha256_text(canonical_json(obj))


class LabelVault:
    """Eligible-row grades. `masked(rows)` -> copy with rows = -1 (training/selection/fusion code sees only this).
    `for_splitter()` releases the grades once to the isolated fold constructor. `scoring_labels(receipt)` releases
    them to the scorer against a seal receipt verified from disk."""

    def __init__(self, labels):
        self.__y = np.asarray(labels, dtype=np.int64).copy()
        if self.__y.ndim != 1 or not np.isin(self.__y, (0, 1, 2)).all():
            raise TuningError("LABEL_VAULT_INPUT")
        self.__splitter_released = False

    @property
    def n(self):
        return int(self.__y.size)

    def masked(self, rows):
        y = self.__y.copy()
        rows = np.asarray(rows)
        if rows.dtype == bool:
            if rows.shape != y.shape:
                raise TuningError("LABEL_VAULT_MASK_SHAPE")
            y[rows] = -1
        else:
            y[rows.astype(np.int64)] = -1
        return y

    def for_splitter(self):
        if self.__splitter_released:
            raise TuningError("PROTOCOL_VIOLATION: splitter labels requested twice")
        self.__splitter_released = True
        return self.__y.copy()

    def scoring_labels(self, seal_receipt):
        if not (isinstance(seal_receipt, dict) and seal_receipt.get("sealed") is True
                and seal_receipt.get("verified_against_disk") is True):
            raise TuningError("PROTOCOL_VIOLATION: label release requested without a verified seal")
        return self.__y.copy()

    def label_digest(self):
        return hashlib.sha256(self.__y.astype("<i8").tobytes()).hexdigest()


@dataclass
class TuningData:
    cohort: np.ndarray
    subject: np.ndarray
    speed: np.ndarray
    duration: np.ndarray
    table_index: np.ndarray
    n_table_rows: int
    kins: list
    vault: LabelVault
    digest: str
    table: dict | None = None
    medication: list | None = None
    fabricated: bool = False

    @property
    def n(self):
        return int(self.cohort.size)

    def S_feat(self):
        return self.speed[:, None]


def _from_campaign(cd, keep_table):
    labels = cd.table["label"][cd.table_index]
    return TuningData(cohort=cd.cohort, subject=cd.subject, speed=cd.speed, duration=cd.duration,
                 table_index=cd.table_index, n_table_rows=cd.n_table_rows, kins=cd.kins, vault=LabelVault(labels),
                 digest=cd.digest, table=cd.table if keep_table else None, medication=cd.medication,
                 fabricated=bool(cd.fabricated))


def load_data(data_dir, h36m=True, kinematics=True, keep_table=False, medication=False):
    """Hash-verified canonical CARE-PD pickles through the sequence content join (identity digest must equal sequence's)."""
    import sequence_units as U
    cd = U.load_campaign_data(h36m=h36m, keep_table=True, medication=medication, raw_dir=data_dir, kinematics=kinematics)
    d = _from_campaign(cd, keep_table)
    check_participant_keys(d)
    return d


def check_participant_keys(d):
    """Participant keys are cohort-scoped and globally unique (a key never occurs in two cohorts)."""
    for s in np.unique(d.subject):
        if np.unique(d.cohort[d.subject == s]).size != 1:
            raise TuningError("PARTICIPANT_KEY_IN_TWO_COHORTS")
    return True

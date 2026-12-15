"""Fabricated inputs of the extension tests. Nothing here is derived from SMPL, CARE-PD or a published network.

  assets()        random body template and 17-joint regressor, and a random checkpoint of a tiny backbone
  TOY_NETWORK     source text of a three-layer stand-in for the two networks that are not distributed
  TOY_TRANSFORM   source text of a stand-in for the window transform that is not distributed
  cohorts()       four small cohorts of random motion; speed depends on the grade, the pose does not
  redirect()      point the file pins and the size gates of this process to fabricated cohorts
  walk()          parametric gait with known stride frequency, amplitudes and phases
  biomech_data()  rows with ordinal grades for the nested selection of the descriptor analysis
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import common as C

PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
FPS = {"3DGait": 30, "BMCLab": 150, "PD-GaM": 25, "T-SDU-PD": 30}
SMALL_BACKBONE = {"dim_feat": 32, "depth": 2, "num_heads": 4}
MARK = "SYNTHID"

TOY_NETWORK = '''"""Toy stand-in for a network that is not distributed. Not a published architecture."""
import torch


class Toy(torch.nn.Module):
    def __init__(self, base=8, attn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.a = torch.nn.Linear(72, base)
        self.drop = torch.nn.Dropout(attn_drop)
        self.b = torch.nn.Linear(base, 3)

    def forward(self, x, mask):
        n, c, t, v = x.shape
        m = mask[:, :, None].to(x.dtype)
        z = torch.relu(self.a(x.permute(0, 2, 1, 3).reshape(n, t, c * v) * m)) * m
        return self.b(self.drop(z.sum(1) / m.sum(1)))


def build(**options):
    return Toy(**options)
'''

TOY_TRANSFORM = '''"""Toy stand-in for the window transform that is not distributed. Not a published method."""
import numpy as np


class Toy:
    def __init__(self, seed, L):
        self.seed, self.L = seed, L

    def fit(self, train_windows, run_seed):
        channels = train_windows[0].shape[1]
        self.w = np.random.default_rng(self.seed).normal(size=(2 * channels, 12))
        walk = train_windows[int(np.random.default_rng(run_seed).integers(len(train_windows)))]
        self.centre = self.project(walk).mean(axis=0)
        return self

    def project(self, X):
        return np.concatenate([X.std(axis=2), np.abs(np.diff(X, axis=2)).mean(axis=2)], axis=1) @ self.w

    def transform(self, X):
        assert X.shape[2] == self.L
        return np.tanh(self.project(X) - self.centre)


def build(seed, L):
    return Toy(seed, L)
'''


# ---- external files --------------------------------------------------------------------------------------------
def assets(folder, checkpoint=True):
    """Write the fabricated files, redirect their pins for this process and register them. Returns {name: path}."""
    import sequence_common as CM
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng, V = np.random.default_rng(5), 6890
    J = np.zeros((24, 3))
    for j in range(1, 24):
        J[j] = J[PARENTS[j]] + rng.normal(0, 0.12, 3) + np.array([0, -0.05, 0])
    lab = np.arange(V) % 24
    Jr, W, H = np.zeros((24, V)), np.zeros((V, 24)), np.zeros((17, V))
    template = J[lab] + rng.normal(0, 0.04, (V, 3))
    for j in range(24):
        Jr[j, lab == j] = 1 / (lab == j).sum()
    W[np.arange(V), lab] = 0.8
    W[np.arange(V), np.maximum(np.array(PARENTS)[lab], 0)] += 0.2
    for k in range(17):
        H[k, np.flatnonzero(lab == k)[:20]] = 1 / 20
    tree = np.array([[4294967295 if p < 0 else p for p in PARENTS], list(range(24))], dtype=np.int64)
    paths = {"SMPL_NEUTRAL.npz": folder / "body.npz", "J_regressor_h36m_correct.npy": folder / "regressor.npy"}
    np.savez(paths["SMPL_NEUTRAL.npz"], v_template=template, J_regressor=Jr, weights=W,
             posedirs=rng.normal(0, 0.002, (V, 3, 207)), J=Jr @ template, kintree_table=tree)
    np.save(paths["J_regressor_h36m_correct.npy"], H)
    if checkpoint:
        import torch
        import sequence_motionbert as MB
        MB.CFG.update(SMALL_BACKBONE)
        torch.manual_seed(9)
        paths["MB_release/latest_epoch.bin"] = folder / "backbone.bin"
        torch.save({"model_pos": {"module." + k: v for k, v in MB.DSTformer(**MB.CFG).state_dict().items()}, "epoch": 1},
                   paths["MB_release/latest_epoch.bin"])
    for name, path in paths.items():
        CM.ASSET_SHA256[name] = CM.sha256_file(path)
    CM.use_assets(paths, True)
    return paths


def toy_network(folder, family):
    """Write and register the toy file of one adapter family."""
    import sequence_common as CM
    path = Path(folder) / f"toy_{family}.py"
    path.write_text(TOY_TRANSFORM if family == "M08" else TOY_NETWORK, encoding="utf-8")
    CM.register_network(family, path)
    return path


# ---- cohorts ---------------------------------------------------------------------------------------------------
def random_pose(rng, T, fps):
    t = np.arange(T) / fps
    f = rng.uniform(0.8, 1.6)
    amp, ph = rng.uniform(0.05, 0.5, (24, 3)), rng.uniform(0, 2 * np.pi, (24, 3))
    rv = rng.normal(0, 0.1, (24, 3))[None] + amp[None] * np.sin(2 * np.pi * f * t[:, None, None] + ph[None])
    yaw = rng.uniform(-np.pi, np.pi) + 0.2 * np.sin(0.3 * t)
    rv[:, 0] = (Rotation.from_rotvec(np.stack([np.zeros(T), yaw, np.zeros(T)], 1)) * Rotation.from_rotvec(rv[:, 0])).as_rotvec()
    return rv.reshape(T, 72)


DESIGN = {"3DGait": (10, 2), "BMCLab": (10, 4), "PD-GaM": (10, 3), "T-SDU-PD": (10, 3)}   # participants, walks each


def cohorts(seed=20261402, design=DESIGN, grades=None, seconds=(1.4, 4.2)):
    """Grades follow (participant + walk) modulo the number of grades of the cohort; BMCLab has one grade per
    medication cell. Walks shorter than one 64-frame window occur."""
    rng, out = np.random.default_rng(seed), {}
    grades = grades or {}
    for name in C.COHORTS:
        fps, (people, walks), k = FPS[name], design[name], grades.get(name, 3)
        out[name] = {}
        for s in range(people):
            rows = {}
            for w in range(walks):
                g = (s + (w % 2 if name == "BMCLab" else w)) % k
                T = int(rng.uniform(*seconds) * fps) + 1
                t = np.arange(T) / fps
                v = 0.4 + 0.25 * (2 - min(g, 2)) - 0.12 * (g == 3) + rng.normal(0, 0.08)
                rows[f"{MARK}_w{w}"] = {
                    "pose": random_pose(rng, T, fps).astype(np.float32), "fps": fps, "UPDRS_GAIT": int(g), "other": None,
                    "trans": np.column_stack([0.02 * np.sin(2 * t), 0.9 + 0.01 * np.sin(6 * t), max(v, 0.05) * t]).astype(np.float32),
                    "beta": np.zeros(10, dtype=np.float32), "medication": ("ON", "OFF")[w % 2] if name == "BMCLab" else None}
            out[name][f"{MARK}_{name}_{s}"] = rows
    return out


def redirect(objs, data_dir):
    """Write the cohorts as pickles and set every pin and size gate of this process to them."""
    import p1_core as Q
    import sequence_units as U
    import biomech_common as BC
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    total = eligible = people = 0
    for name in C.COHORTS:
        file_name = C.FILES[name][0]
        (data_dir / file_name).write_bytes(pickle.dumps(objs[name], protocol=5))
        C.FILES[name] = (file_name, *C.hash_file(data_dir / file_name))
        labels = [[r["UPDRS_GAIT"] for r in w.values()] for w in objs[name].values()]
        flat = np.array([g for x in labels for g in x])
        C.EXPECTED_SUBJECTS[name] = len(labels)
        C.EXPECTED_CLASS_WALKS[name] = tuple(int((flat == k).sum()) for k in range(4))
        n, m = int((flat < 3).sum()), sum(min(x) < 3 for x in labels)
        U.ELIGIBLE[name] = BC.ELIGIBLE[name] = (n, m)
        total, eligible, people = total + flat.size, eligible + n, people + m
    C.TOTAL_WALKS_RANGE = (total, total)
    Q.EXPECTED_TOTALS = {"walks_all": total, "walks_eligible": eligible, "subjects_eligible": people}
    Q.check_stops.__defaults__ = (Q.EXPECTED_TOTALS,)


def campaign_data(h36m=True, kinematics=True, keep_table=False, medication=False, objs=None):
    """Campaign data of fabricated cohorts through the production content join."""
    import p1_core as Q
    import sequence_units as U
    objs = cohorts() if objs is None else objs
    expected = {n: (sum(r["UPDRS_GAIT"] < 3 for w in c.values() for r in w.values()), len(c)) for n, c in objs.items()}
    d = U.build_campaign_data(objs, Q.build_table(objs), h36m=h36m, keep_table=keep_table, medication=medication,
                              kinematics=kinematics, expected=expected)
    d.fabricated = True
    return d


def draws(data, n_boot=300, seed=20261299):
    import p0_core as P
    return P.draw_counts([np.unique(data.subject[data.cohort == c]).size for c in range(4)], n_boot, seed)


# ---- descriptor analysis ---------------------------------------------------------------------------------------
def template():
    """Symmetric 24-joint template: arms hanging, y up, z forward, x to the left of the body."""
    J0 = np.zeros((24, 3))
    half = {1: (0.09, -0.08, 0.0), 4: (0.10, -0.46, 0.0), 7: (0.10, -0.86, -0.03), 10: (0.11, -0.92, 0.10),
            13: (0.07, 0.44, 0.0), 16: (0.18, 0.47, -0.01), 18: (0.20, 0.20, -0.02), 20: (0.21, -0.05, 0.0), 22: (0.21, -0.12, 0.01)}
    for j, (x, y, z) in half.items():
        J0[j], J0[j + 1] = (x, y, z), (-x, y, z)
    for j, p in {3: (0.0, 0.11, -0.01), 6: (0.0, 0.24, 0.0), 9: (0.0, 0.30, 0.0), 12: (0.0, 0.52, -0.01), 15: (0.0, 0.62, 0.04)}.items():
        J0[j] = p
    return J0


def walk(fps=30.0, duration=8.0, f=1.0, hip=0.35, knee=0.6, arm_l=0.25, arm_r=0.25, yaw=0.0, noise=0.0, rng=None):
    """(T, 72) axis-angle pose. f is the stride frequency in Hz; yaw turns the whole walk."""
    T = int(round(duration * fps))
    w, zero = 2 * np.pi * f * np.arange(T) / fps, np.zeros(T)
    about = lambda axis, a: Rotation.from_rotvec(np.stack([a if i == axis else zero for i in range(3)], -1))  # noqa: E731
    R = [Rotation.identity(T) for _ in range(24)]
    R[0] = about(1, yaw + 0.08 * np.sin(w))
    R[1], R[2] = about(0, -hip * np.sin(w)), about(0, hip * np.sin(w))
    R[4], R[5] = about(0, knee * (1 - np.cos(w)) / 2), about(0, knee * (1 + np.cos(w)) / 2)
    R[9] = about(1, -0.06 * np.sin(w))
    R[16], R[17] = about(0, arm_l * np.sin(w)), about(0, -arm_r * np.sin(w))
    rv = np.stack([r.as_rotvec() for r in R], axis=1)
    if noise:
        rv = rv + rng.normal(0, noise, rv.shape)
    return rv.reshape(T, 72)


def biomech_data(seed=3, walks=(3, 3, 4, 4), people=(9, 9, 9, 9), signal=0.0, n_b=25):
    import biomech_common as BC
    rng = np.random.default_rng(seed)
    cohort, subject, y, med = [], [], [], []
    for c in range(4):
        for p in range(people[c]):
            for w in range(walks[c]):
                cohort.append(c)
                subject.append(sum(people[:c]) + p)
                y.append((p + (w % 2)) % 3)
                if c == 1:
                    med.append(("ON", "OFF")[w % 2])
    cohort, subject, y = np.array(cohort), np.array(subject), np.array(y)
    n = y.size
    speed = 1.1 - 0.2 * y + rng.normal(0, 0.15, n)
    B = rng.normal(0, 1, (n, n_b))
    B[:, 0] += signal * (y - 1)
    B[rng.random((n, n_b)) < 0.05] = np.nan
    d = BC.Data(cohort, subject, speed, rng.uniform(4, 20, n), rng.normal(0, 1, (n, 21)), "FABRICATED", med,
                BC.LabelVault(y), fabricated=True)
    return d, B

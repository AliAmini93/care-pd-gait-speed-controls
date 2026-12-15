"""Label-free kinematic inputs of the sequence models.

Pose rotations are resampled to 30 Hz (30 Hz unchanged; 150 Hz: hemisphere-aligned quaternions, zero-phase Butterworth
order 4 at 12 Hz, every fifth frame; 25 Hz: quaternion SLERP). Forward kinematics uses the neutral SMPL template
(beta = 0), root-centred, without the recorded translation. Windows have 64 frames with stride 32; the heading of each
window is removed. Streams: joint (J), bone (B), joint motion (JM), bone motion (BM); H36M-17 joints in one fixed
orthographic view at 45 degrees for MotionBERT; 23 root-relative joint trajectories for MultiROCKET.
crop_scale_fixed() is an adaptation of MotionBERT code (Apache-2.0); see THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal
from scipy.spatial.transform import Rotation

import representation_core as RC

from sequence_common import PreflightError, asset_path

W = 64
STRIDE = 32
SMPL_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21)
N_J = 24
BMC_FILTER = {"order": 4, "fc_hz": 12.0, "fs_hz": 150.0, "padtype": "odd", "stride": 5}
H36M_NAMES = ("Pelvis", "RHip", "RKnee", "RAnkle", "LHip", "LKnee", "LAnkle", "Spine", "Thorax", "Neck", "Head",
              "LShoulder", "LElbow", "LWrist", "RShoulder", "RElbow", "RWrist")
AZIMUTH_DEG = 45.0
CROP_RATIO = 2.0


def bmclab_lowpass_decimate(R):
    """150 -> 30 Hz: quaternions, hemisphere alignment, Butterworth(4, 12 Hz) sosfiltfilt 'odd', renorm, stride 5."""
    R = np.asarray(R, dtype=np.float64)
    T, J = R.shape[:2]
    if T < 16:
        raise PreflightError("REP_BMC_TOO_SHORT")
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(T, J, 4)
    for t in range(1, T):
        flip = (q[t] * q[t - 1]).sum(axis=-1) < 0
        q[t, flip] *= -1
    sos = signal.butter(BMC_FILTER["order"], BMC_FILTER["fc_hz"], btype="low", fs=BMC_FILTER["fs_hz"], output="sos")
    qf = signal.sosfiltfilt(sos, q, axis=0, padtype=BMC_FILTER["padtype"])
    n = np.linalg.norm(qf, axis=-1, keepdims=True)
    if np.any(n < 1e-8):
        raise PreflightError("REP_BMC_DEGENERATE_QUAT")
    out = Rotation.from_quat((qf / n).reshape(-1, 4)).as_matrix().reshape(T, J, 3, 3)
    return out[::BMC_FILTER["stride"]]


def resample_to_30hz(R, fps):
    """(T, 24, 3, 3) at fps -> 30 Hz: 30 unchanged, 150 filtered with stride 5, 25 by SLERP."""
    fps = float(fps)
    if abs(fps - 30.0) < 1e-9:
        return np.asarray(R, dtype=np.float64).copy()
    if abs(fps - 150.0) < 1e-9:
        return bmclab_lowpass_decimate(R)
    if abs(fps - 25.0) < 1e-9:
        return RC.resample_rotations(np.asarray(R, dtype=np.float64), 25.0)
    raise PreflightError("REP_FPS_UNEXPECTED")


def pose_to_rotations(pose):
    pose = np.asarray(pose)
    if pose.ndim != 2 or pose.shape[1] != 72 or not np.isfinite(pose).all():
        raise PreflightError("REP_POSE_INVALID")
    return RC.rotvec_to_matrix(pose.astype(np.float64).reshape(-1, N_J, 3))


def load_smpl():
    with np.load(asset_path("SMPL_NEUTRAL.npz"), allow_pickle=False) as d:
        out = {k: np.asarray(d[k], dtype=np.float64) for k in ("v_template", "J_regressor", "weights", "posedirs", "J")}
        kin = np.asarray(d["kintree_table"])
    J0 = out["J_regressor"] @ out["v_template"]
    parents = tuple(-1 if int(x) == 4294967295 else int(x) for x in kin[0])
    dev = float(np.abs(J0 - out["J"]).max())
    if dev > 1e-6 or parents != SMPL_PARENTS:
        raise PreflightError("SMPL template check failed")
    out["J0"] = J0
    out["J0_dev"] = dev
    return out


def load_h36m_regressor():
    Jr = np.load(asset_path("J_regressor_h36m_correct.npy"), allow_pickle=False)
    if Jr.shape != (17, 6890) or not np.isfinite(Jr).all():
        raise PreflightError("H36M regressor shape")
    return np.asarray(Jr, dtype=np.float64)


def fk_root_centred(R, J0, parents=SMPL_PARENTS):
    """Local rotations (K, 24, 3, 3) -> global rotations G and root-centred joint positions P (K, 24, 3), float64."""
    R = np.asarray(R, dtype=np.float64)
    K = R.shape[0]
    G = np.empty_like(R)
    P = np.zeros((K, N_J, 3))
    G[:, 0] = R[:, 0]
    for j in range(1, N_J):
        pj = parents[j]
        G[:, j] = G[:, pj] @ R[:, j]
        P[:, j] = P[:, pj] + G[:, pj] @ (J0[j] - J0[pj])
    return G, P


def eval_starts(K, length=W, stride=STRIDE):
    """K >= length: starts 0, stride, ... with s + length <= K, plus K - length if absent; K < length: [0]."""
    K = int(K)
    if K < length:
        return [0]
    s = list(range(0, K - length + 1, stride))
    if s[-1] != K - length:
        s.append(K - length)
    return sorted(set(s))


def central_start(K, length=W):
    return (int(K) - length) // 2 if K >= length else 0


def crop_start(K, rng, length=W):
    return RC.crop_start(int(K), rng, length)


def window_yaw(root, start, n):
    return RC.yaw_matrix(-RC.window_heading(root[start:start + n]))


def window_streams(P, root, start, length=W):
    """J, B, JM, BM (length, 24, 3) float32 for one window of a walk plus the frame mask (length,) bool."""
    K = P.shape[0]
    if not 0 <= start < K:
        raise PreflightError("REP_WINDOW_START")
    n = min(length, K - start)
    Ry = window_yaw(root, start, n)
    Jw = np.zeros((length, N_J, 3))
    Jw[:n] = P[start:start + n] @ Ry.T
    par = np.array([0] + list(SMPL_PARENTS[1:]))
    Bw = Jw - Jw[:, par]
    Bw[:, 0] = 0.0
    mask = np.zeros(length, dtype=bool)
    mask[:n] = True
    mm = np.zeros(length, dtype=bool)
    mm[:-1] = mask[:-1] & mask[1:]
    JM = np.zeros_like(Jw)
    BM = np.zeros_like(Bw)
    JM[:-1] = (Jw[1:] - Jw[:-1]) * mm[:-1, None, None]
    BM[:-1] = (Bw[1:] - Bw[:-1]) * mm[:-1, None, None]
    return {"J": Jw.astype(np.float32), "B": Bw.astype(np.float32), "JM": JM.astype(np.float32),
            "BM": BM.astype(np.float32)}, mask


def bone_length_spread(P, parents=SMPL_PARENTS):
    """Max over bones of (max - min) bone length across frames (constant to 1e-9 m for FK)."""
    par = np.array(parents[1:])
    L = np.linalg.norm(P[:, 1:] - P[:, par], axis=-1)
    return float((L.max(axis=0) - L.min(axis=0)).max())


def h36m_support(Jr, tol=0.0):
    return np.flatnonzero(np.abs(Jr).sum(axis=0) > tol)


def lbs_h36m_rootcentred(R, smpl, Jr, support=None):
    """Root-centred H36M-17 3D joints (K, 17, 3) from SMPL LBS (beta = 0), restricted to the regressor support.

    v_posed = v_template + posedirs . vec(R_j - I); A_j from the FK chain (no trans); vertices root-centred by the
    posed joint 0 (= J0_0). Heading removal per window is a yaw pre-rotation of these points (exact identity)."""
    R = np.asarray(R, dtype=np.float64)
    K = R.shape[0]
    S = h36m_support(Jr) if support is None else support
    vt = smpl["v_template"][S]
    pd = smpl["posedirs"][S].reshape(len(S) * 3, 207)
    Wt = smpl["weights"][S]
    J0 = smpl["J0"]
    Jrs = Jr[:, S]
    G, P = fk_root_centred(R, J0)
    Pw = P + J0[0]
    out = np.empty((K, 17, 3))
    for a in range(0, K, 128):
        b = min(K, a + 128)
        pose_feat = (R[a:b, 1:] - np.eye(3)).reshape(b - a, 207)
        v_posed = vt[None] + (pose_feat @ pd.T).reshape(b - a, len(S), 3)
        Tsum = np.einsum("sj,tjab->tsab", Wt, G[a:b])
        off = np.einsum("sj,tja->tsa", Wt, Pw[a:b] - np.einsum("tjab,jb->tja", G[a:b], J0))
        verts = np.einsum("tsab,tsb->tsa", Tsum, v_posed) + off - J0[0]
        out[a:b] = np.einsum("ks,tsa->tka", Jrs, verts)
    return out


def orthographic(X, azimuth_deg=AZIMUTH_DEG):
    """u = x cos(a) + z sin(a), v = -y (camera at azimuth a from the subject's front towards its right)."""
    a = math.radians(azimuth_deg)
    return np.stack([X[..., 0] * math.cos(a) + X[..., 2] * math.sin(a), -X[..., 1]], axis=-1)


def crop_scale_fixed(motion, ratio=CROP_RATIO):
    """MotionBERT crop_scale with a fixed ratio (scale_range [2, 2]); motion (T, 17, 3) with channel 2 occupancy."""
    result = np.array(motion, dtype=np.float64, copy=True)
    valid = motion[motion[..., 2] != 0][:, :2]
    if len(valid) < 4:
        return np.zeros(motion.shape)
    xmin, xmax = valid[:, 0].min(), valid[:, 0].max()
    ymin, ymax = valid[:, 1].min(), valid[:, 1].max()
    scale = max(xmax - xmin, ymax - ymin) * ratio
    if scale == 0:
        return np.zeros(motion.shape)
    xs, ys = (xmin + xmax - scale) / 2, (ymin + ymax - scale) / 2
    result[..., :2] = (motion[..., :2] - [xs, ys]) / scale
    result[..., :2] = (result[..., :2] - 0.5) * 2
    return np.clip(result, -1, 1)


def h36m_window(X3, root, start, length=W):
    """(length, 17, 3) float32 MotionBERT input [u, v, occupancy] for one window, plus mask. Padded frames zero."""
    K = X3.shape[0]
    n = min(length, K - start)
    Ry = window_yaw(root, start, n)
    pts = X3[start:start + n] @ Ry.T
    m = np.zeros((length, 17, 3))
    m[:n, :, :2] = orthographic(pts)
    m[:n, :, 2] = 1.0
    out = crop_scale_fixed(m)
    out[n:] = 0.0
    mask = np.zeros(length, dtype=bool)
    mask[:n] = True
    return out.astype(np.float32), mask


def multirocket_windows(P, root, length=64, stride=32):
    """(n_windows, 69, length) float64 J-without-root series per window (heading removed per window);
    walks shorter than `length` are symmetric-reflection padded to `length`."""
    K = P.shape[0]
    out = []
    for s in eval_starts(K, length, stride):
        n = min(length, K - s)
        Ry = window_yaw(root, s, n)
        x = (P[s:s + n, 1:] @ Ry.T).reshape(n, 69).T
        if n < length:
            x = np.pad(x, ((0, 0), (0, length - n)), mode="symmetric")
        out.append(x)
    return np.stack(out)


class WalkKinematics:
    """Per-walk label-free arrays at 30 Hz: root rotation (K,3,3) f64, positions (K,24,3) f64, optional H36M (K,17,3)."""

    def __init__(self, pose, fps, smpl, Jr=None, support=None):
        R = resample_to_30hz(pose_to_rotations(pose), fps)
        _, P = fk_root_centred(R, smpl["J0"])
        self.K = R.shape[0]
        self.root = R[:, 0].copy()
        self.P = P
        self.X3 = lbs_h36m_rootcentred(R, smpl, Jr, support) if Jr is not None else None

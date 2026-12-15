"""Biomechanical descriptors of one walk: 25 candidates in four families, label-free.

Poses are resampled to 30 Hz and passed through neutral-template forward kinematics (beta = 0, root-centred). A heading
frame follows the pelvis yaw smoothed over 31 frames. Lengths are fractions of the neutral leg length. Recorded
translation is never used, and no heel strike or contact event is detected.

  G  step, base, arm, trunk and limb geometry
  R  thorax-pelvis relative rotations (Karcher mean on SO(3), log maps), pelvis rotation, short-window dispersion
  C  Ledoit-Wolf shrunk correlation of ten gait signals: effective dimension, first share, drift, coupling
  T  coordination and regularity at a least-squares stride frequency

A descriptor is NaN when its fixed support rule is not met. Some candidates need a minimum
walk length. The label-free exclusion rule in biomech_select decides which candidates stay.
"""
from __future__ import annotations


import numpy as np
from scipy.spatial.transform import Rotation

FS = 30.0
HEAD_SMOOTH = 31
J = {"pelvis": 0, "l_hip": 1, "r_hip": 2, "spine1": 3, "l_knee": 4, "r_knee": 5, "spine2": 6, "l_ankle": 7,
     "r_ankle": 8, "spine3": 9, "l_foot": 10, "r_foot": 11, "neck": 12, "l_collar": 13, "r_collar": 14, "head": 15,
     "l_shoulder": 16, "r_shoulder": 17, "l_elbow": 18, "r_elbow": 19, "l_wrist": 20, "r_wrist": 21}
FAMILIES = {
    "G": ("G01_step_amp", "G02_step_amp_asym", "G03_base_width", "G04_base_width_iqr", "G05_arm_swing_amp",
          "G06_arm_swing_asym", "G07_arm_leg_ratio", "G08_trunk_sagittal_incl", "G09_ankle_lift",
          "G10_knee_flex_median", "G11_elbow_flex_median"),
    "R": ("R01_thorax_pelvis_twist_amp", "R02_thorax_pelvis_dispersion", "R03_thorax_pelvis_flexion",
          "R04_pelvis_yaw_osc_amp", "R05_thorax_shortwin_dispersion"),
    "C": ("C01_synergy_eff_dim", "C02_synergy_first_share", "C03_cov_half_drift", "C04_coupling_strength"),
    "T": ("T01_lr_antiphase_dev", "T02_arm_leg_antiphase_dev", "T03_thorax_pelvis_rel_phase", "T04_stride_acf",
          "T06_step_amp_cv"),
}
NAMES = tuple(n for f in ("G", "R", "C", "T") for n in FAMILIES[f])
FAMILY_OF = {n: f for f, ns in FAMILIES.items() for n in ns}
MIN_STEP = 0.05
MIN_ARM_SUM = 0.02
MIN_LEG_AMP = 0.01
MIN_ARM_AMP = 0.005
MIN_YAW_AMP = 0.005
MIN_R2 = 0.5
F_BAND = (0.3, 2.5)
F_STEP = 0.005
MIN_CYCLES = 1.5
UNIQUE_RADIUS = np.pi / 2
SD_MIN = 1e-6
MIN_COV_FRAMES = 30
COV_SIGNALS = ("l_ankle_ap", "r_ankle_ap", "l_ankle_vert", "r_ankle_vert", "l_arm_swing", "r_arm_swing",
               "thorax_pelvis_twist", "pelvis_yaw_osc", "trunk_sagittal_incl", "head_lateral")


def yaw_matrix(psi):
    psi = np.asarray(psi, dtype=np.float64)
    c, s = np.cos(psi), np.sin(psi)
    o, z = np.ones_like(c), np.zeros_like(c)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def forward_yaw(Rm):
    """Unwrapped yaw (about +y) of the body forward axis R e_z for (K, 3, 3) global rotations; degenerate frames
    (forward axis vertical) repeat the previous valid yaw (0 if none)."""
    f = Rm[:, :, 2]
    fx, fz = f[:, 0], f[:, 2]
    ok = np.hypot(fx, fz) > 1e-6
    psi = np.arctan2(fx, fz)
    if not ok.all():
        last = 0.0
        for t in range(psi.size):
            if ok[t]:
                last = psi[t]
            else:
                psi[t] = last
    return np.unwrap(psi)


def moving_average(x, w=HEAD_SMOOTH):
    """Centred moving average with shrinking windows at the edges."""
    x = np.asarray(x, dtype=np.float64)
    h = w // 2
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(x.size)
    lo, hi = np.maximum(0, i - h), np.minimum(x.size, i + h + 1)
    return (c[hi] - c[lo]) / (hi - lo)


def pct_range(x):
    return float(np.percentile(x, 95) - np.percentile(x, 5))


def iqr(x):
    return float(np.percentile(x, 75) - np.percentile(x, 25))


def angle_between(u, v):
    nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    c = np.einsum("...i,...i->...", u, v) / np.maximum(nu * nv, 1e-12)
    return np.arccos(np.clip(c, -1.0, 1.0))


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def project_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def log_residuals(M, Rs):
    """Rotation vectors v_i = log(M^T R_i) (body coordinates of M), angles in [0, pi]."""
    return Rotation.from_matrix(np.einsum("ji,njk->nik", M, Rs)).as_rotvec()


def karcher_mean(Rs, iters=100, tol=1e-12):
    """Riemannian (Karcher) mean on SO(3) by the fixed-point iteration M <- M exp(mean_i log(M^T R_i)), initialised at
    the SO(3) projection of the arithmetic mean (Moakher 2002). Returns (M, residual rotation vectors, ok); ok is
    False when a residual angle reaches pi/2 (outside the ball in which the mean is unique; widely spread sets can
    otherwise settle on an antipodal critical point) or the iteration does not converge."""
    Rs = np.asarray(Rs, dtype=np.float64)
    M = project_so3(Rs.sum(axis=0))
    ok = True
    for _ in range(iters):
        V = log_residuals(M, Rs)
        d = V.mean(axis=0)
        M = M @ Rotation.from_rotvec(d).as_matrix()
        if np.linalg.norm(d) < tol:
            break
    else:
        ok = False
    V = log_residuals(M, Rs)
    if np.linalg.norm(V, axis=1).max() >= UNIQUE_RADIUS:
        ok = False
    return M, V, ok


def lw_shrunk(Z):
    """Ledoit-Wolf shrunk covariance of column-standardised Z (n, d) with a fixed eigenvalue floor
    (1e-8 x mean eigenvalue) so it is SPD even for n < d or constant columns."""
    from sklearn.covariance import ledoit_wolf
    S, _ = ledoit_wolf(Z, assume_centered=False)
    w, U = np.linalg.eigh((S + S.T) / 2)
    floor = 1e-8 * max(float(np.mean(w)), 1e-12)
    w = np.maximum(w, floor)
    return (U * w) @ U.T, w


def standardize(X):
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    Z = np.where(sd > 1e-9, (X - mu) / np.where(sd > 1e-9, sd, 1.0), 0.0)
    return Z


def spd_log(S):
    w, U = np.linalg.eigh((S + S.T) / 2)
    return (U * np.log(w)) @ U.T


def ls_design(n, f, fs=FS):
    t = np.arange(n) / fs
    return np.column_stack([np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t), np.ones(n), t - t.mean()])


def ls_sinusoid(x, f, fs=FS):
    """Least-squares fit x ~ a cos + b sin + c + d t at frequency f: (amplitude, phase, R2 of the sinusoid
    relative to the detrended signal). x ~ A cos(2 pi f t + phi) with phi = atan2(-b, a)."""
    x = np.asarray(x, dtype=np.float64)
    X = ls_design(x.size, f, fs)
    coef, *_ = np.linalg.lstsq(X, x, rcond=None)
    a, b = coef[0], coef[1]
    tr = X[:, 2:] @ np.linalg.lstsq(X[:, 2:], x, rcond=None)[0]
    resid_trend = x - tr
    ss = float(resid_trend @ resid_trend)
    fit = X @ coef
    r2 = 1.0 - float((x - fit) @ (x - fit)) / ss if ss > 1e-18 else 0.0
    return float(np.hypot(a, b)), float(np.arctan2(-b, a)), r2


def stride_frequency(x, fs=FS):
    """f0 = argmax over the band of the LS-sinusoid R2 of x (detrended); (f0, R2, valid)."""
    x = np.asarray(x, dtype=np.float64)
    dur = x.size / fs
    lo = max(F_BAND[0], MIN_CYCLES / dur)
    if lo > F_BAND[1] or x.size < 8:
        return float("nan"), 0.0, False
    freqs = np.arange(lo, F_BAND[1] + 1e-9, F_STEP)
    t = np.arange(x.size) / fs
    base = np.column_stack([np.ones(x.size), t - t.mean()])
    xr = x - base @ np.linalg.lstsq(base, x, rcond=None)[0]
    ss = float(xr @ xr)
    if ss <= 1e-18:
        return float("nan"), 0.0, False
    best_f, best_r2 = float("nan"), -1.0
    for f in freqs:
        _, _, r2 = ls_sinusoid(x, f, fs)
        if r2 > best_r2 + 1e-12:
            best_f, best_r2 = float(f), r2
    return best_f, float(best_r2), bool(best_r2 >= MIN_R2)


def kinematics(pose, fps, J0):
    """30 Hz local rotations R, global rotations G, root-centred positions P (neutral template)."""
    import sequence_kinematics as K
    R = K.resample_to_30hz(K.pose_to_rotations(pose), fps)
    G, P = K.fk_root_centred(R, J0)
    return R, G, P


def leg_length(J0):
    return float(np.linalg.norm(J0[1] - J0[4]) + np.linalg.norm(J0[4] - J0[7]))


def walk_features(pose, fps, J0, return_aux=False):
    """All candidate descriptors (NAMES order) for one walk; NaN where a fixed support rule is not met."""
    _, G, P = kinematics(pose, fps, J0)
    return features_from_fk(G, P, J0, return_aux=return_aux)


def features_from_fk(G, P, J0, return_aux=False):
    K = P.shape[0]
    L = leg_length(J0)
    out = dict.fromkeys(NAMES, float("nan"))
    aux = {"K": K}
    psi_p = forward_yaw(G[:, 0])
    psi_s = moving_average(psi_p)
    H = yaw_matrix(-psi_s)
    Q = np.einsum("tij,tkj->tki", H, P)
    la, ra = J["l_ankle"], J["r_ankle"]
    dz = (Q[:, la, 2] - Q[:, ra, 2]) / L
    out["G01_step_amp"] = step = pct_range(dz)
    ap, an = max(float(np.percentile(dz, 95)), 0.0), max(-float(np.percentile(dz, 5)), 0.0)
    out["G02_step_amp_asym"] = abs(ap - an) / (ap + an) if (ap + an) >= MIN_STEP else float("nan")
    dx = (Q[:, la, 0] - Q[:, ra, 0]) / L
    out["G03_base_width"] = float(np.median(np.abs(dx)))
    out["G04_base_width_iqr"] = iqr(dx)
    wl = (Q[:, J["l_wrist"], 2] - Q[:, J["l_shoulder"], 2]) / L
    wr = (Q[:, J["r_wrist"], 2] - Q[:, J["r_shoulder"], 2]) / L
    al, ar = pct_range(wl), pct_range(wr)
    out["G05_arm_swing_amp"] = arm = (al + ar) / 2
    out["G06_arm_swing_asym"] = abs(al - ar) / (al + ar) if (al + ar) >= MIN_ARM_SUM else float("nan")
    out["G07_arm_leg_ratio"] = arm / step if step >= MIN_STEP else float("nan")
    incl = np.arctan2(Q[:, J["neck"], 2], Q[:, J["neck"], 1])
    out["G08_trunk_sagittal_incl"] = float(np.median(incl))
    out["G09_ankle_lift"] = (pct_range(Q[:, la, 1] / L) + pct_range(Q[:, ra, 1] / L)) / 2
    kf = [np.median(angle_between(P[:, k] - P[:, h], P[:, a] - P[:, k])) for h, k, a in ((1, 4, 7), (2, 5, 8))]
    out["G10_knee_flex_median"] = float(np.mean(kf))
    ef = [np.median(angle_between(P[:, e] - P[:, s], P[:, w] - P[:, e])) for s, e, w in ((16, 18, 20), (17, 19, 21))]
    out["G11_elbow_flex_median"] = float(np.mean(ef))
    Rrel = np.einsum("tji,tjk->tik", G[:, 0], G[:, J["spine3"]])
    M, V, ok = karcher_mean(Rrel)
    twist = V[:, 1]
    if ok:
        out["R01_thorax_pelvis_twist_amp"] = pct_range(twist)
        out["R02_thorax_pelvis_dispersion"] = float(np.sqrt(np.mean(np.sum(V ** 2, axis=1))))
        up = M[:, 1]
        out["R03_thorax_pelvis_flexion"] = float(np.arctan2(up[2], up[1]))
    yaw_osc = psi_p - psi_s
    out["R04_pelvis_yaw_osc_amp"] = pct_range(yaw_osc)
    A = np.einsum("tij,tjk->tik", H, G[:, J["spine3"]])
    disp = []
    for s0 in range(0, K, 30):
        seg = A[s0:s0 + 30]
        if seg.shape[0] < 15:
            continue
        _, Vw, okw = karcher_mean(seg)
        if not okw:
            disp = None
            break
        disp.append(np.sqrt(np.mean(np.sum(Vw ** 2, axis=1))))
    if disp:
        out["R05_thorax_shortwin_dispersion"] = float(np.mean(disp))
    psi_t = forward_yaw(G[:, J["spine3"]])
    if ok:
        sig = np.column_stack([Q[:, la, 2] / L, Q[:, ra, 2] / L, Q[:, la, 1] / L, Q[:, ra, 1] / L, wl, wr,
                               twist, yaw_osc, incl, Q[:, J["head"], 0] / L])
        d = sig.shape[1]
        if K >= MIN_COV_FRAMES and np.all(sig.std(axis=0) > SD_MIN):
            S, w = lw_shrunk(standardize(sig))
            p = w / w.sum()
            out["C01_synergy_eff_dim"] = float(np.exp(-np.sum(p * np.log(p))) / d)
            out["C02_synergy_first_share"] = float(w.max() / w.sum())
            out["C04_coupling_strength"] = float(np.linalg.norm(spd_log(S)) / np.sqrt(d))
            h = K // 2
            if K >= 90 and np.all(sig[:h].std(axis=0) > SD_MIN) and np.all(sig[h:].std(axis=0) > SD_MIN):
                S1, _ = lw_shrunk(standardize(sig[:h]))
                S2, _ = lw_shrunk(standardize(sig[h:]))
                out["C03_cov_half_drift"] = float(np.linalg.norm(spd_log(S1) - spd_log(S2)) / np.sqrt(d))
    f0, r2, valid = stride_frequency(dz)
    aux.update(f0=f0, f0_r2=r2, f0_valid=valid)
    if valid:
        aL, phL, _ = ls_sinusoid(Q[:, la, 2] / L, f0)
        aR, phR, _ = ls_sinusoid(Q[:, ra, 2] / L, f0)
        if min(aL, aR) >= MIN_LEG_AMP:
            out["T01_lr_antiphase_dev"] = float(np.pi - abs(wrap(phL - phR)))
        devs = []
        for wsig, (aa, pha) in ((wl, (aL, phL)), (wr, (aR, phR))):
            aw, phw, _ = ls_sinusoid(wsig, f0)
            if aw >= MIN_ARM_AMP and aa >= MIN_LEG_AMP:
                devs.append(np.pi - abs(wrap(phw - pha)))
        if devs:
            out["T02_arm_leg_antiphase_dev"] = float(np.mean(devs))
        at, pht, _ = ls_sinusoid(np.unwrap(wrap(psi_t - psi_s)), f0)
        apl, php, _ = ls_sinusoid(yaw_osc, f0)
        if min(at, apl) >= MIN_YAW_AMP:
            out["T03_thorax_pelvis_rel_phase"] = float(abs(wrap(pht - php)))
        lag = int(round(FS / f0))
        x = dz - ls_design(K, f0)[:, 2:] @ np.linalg.lstsq(ls_design(K, f0)[:, 2:], dz, rcond=None)[0]
        if K >= 2 * lag and lag >= 1:
            den = float(x @ x) / K
            if den > 1e-18:
                out["T04_stride_acf"] = float((x[:-lag] @ x[lag:]) / (K - lag) / den)
        nwin = K // lag if lag >= 1 else 0
        if nwin >= 3:
            rng = np.array([np.ptp(dz[i * lag:(i + 1) * lag]) for i in range(nwin)])
            if rng.mean() >= 0.02:
                out["T06_step_amp_cv"] = float(rng.std(ddof=1) / rng.mean())
    if return_aux:
        aux["thorax_heading_frame"] = A
    vec = np.array([out[n] for n in NAMES], dtype=np.float64)
    vec[~np.isfinite(vec)] = np.nan
    return (vec, aux) if return_aux else vec

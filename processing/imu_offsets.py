"""
Absolute starting angles for the mocap data, using gravity as the reference.

Problem: mocap_to_q measures every hinge angle relative to the FIRST FRAME of the take,
so the simulation assumes the setup started at q2 = q3 = 0. In reality the inner ring
and the pendulum were a few degrees off.

Solution: find one still moment where the true angle is known, and shift the whole
Motive signal so it matches there. That moment is the IMU "baseline" phase (5 s, still,
right before actuation).

    q3 (pendulum): IMU roll during the baseline (gravity-referenced, the angle you set
                   to ~0 before every test), minus the ring tilt about the pendulum hinge.
    q2 (inner ring): Motive only. The two fitted hinge axes span the ring plane of the
                   model (frame B); its tilt from vertical (Motive Y is up) is q2.

offset = true angle - Motive angle, averaged over the baseline window.
Sync between IMU and Motive only has to be rough: the baseline is still.

Usage in the notebook:

    from imu_offsets import imu_offsets
    offs = imu_offsets(take)                   # {"q2": ..., "q3": ...} [rad]
    kin = load_q(take, zero_offsets=offs)

Assumption: IMU roll = 0 means model q3 = 0 (IMU board square on the pendulum).
The printed mount check tests the axis part of this.

FIXED HINGE AXES (2026-11-13), pass axes=hinge_axes.load_axes(...):
    The ring tilt about the pendulum hinge (step 6) is computed from the ring-plane normal
    = q2 axis x q3 axis. Without `axes`, both axes are fitted from THIS take. When the ring
    hardly moves in a take (balanced push runs: q2 changes 1-5 deg), the fitted q2 axis is
    mostly marker noise and was up to 37 deg off. The ring then seemed tilted about the
    pendulum hinge by up to 32 deg (physically about 0: the ring only turns about the q2
    axis), and that fake tilt went straight into q3 and q2. On 27_10 this gave rest
    angles of q3 = -33 .. +20 deg while the raw IMU roll was within +-1.9 deg in every still
    take. With fixed axes per session: q3 rest within about +-2 deg, as set in the test.
    See HINGE_AXES_NOTES.md.
"""
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import correlate, correlation_lags
from scipy.spatial.transform import Rotation as R

from mocap_to_q import load_take, get_rotation, hinge_angle, joint_angles, HINGES
import paths


# --- SETTINGS -------------------------------------------------------------
IMU_ROOT = paths.IMU

# Sync
FS          = 200      # Hz; common time grid used for syncing
SYNC_WINDOW = 4.0      # s after the baseline used to fit the IMU mounting

# IMU logs whose file time is within this range after the take start are candidates [s].
# (The IMU file times run ~1 min behind the Motive take names.)
# This is a range that matches the Motive test take to the IMU log.
PAIR_RANGE = (-60, 180)
# The IMU file time is written when the log ends, so it lies close to the END of the Motive take:
# on 09_10 and 27_10 every correct pair is within -21 .. +12 s of the take end. Logs within this
# range of the take end are preferred; PAIR_RANGE is only the fallback if none is there.
# (Without this, a neighbouring run with a similar motion, e.g. the next swing150, could win on sync match.)
END_RANGE = (-25, 15)

MAX_MOUNT_DEG = 3.0    # warn if the IMU roll axis is further than this from the pendulum hinge


# --- IMU loading and sync (copied from compare_imu.py, which runs on import) ----
def load_imu(path):
    """IMU log -> DataFrame (lines starting with # are skipped)."""
    return pd.read_csv(path, comment="#")


def body_rate(rot, time):
    """Angular velocity [rad/s] in the body's own axes, from a series of orientations."""
    w = (rot[:-1].inv() * rot[1:]).as_rotvec() / np.diff(time)[:, None]
    return np.vstack([w, w[-1]])


def smooth_on_grid(t, y, grid, n=10):
    """Interpolate y onto grid and smooth it with an n-sample moving average."""
    return np.convolve(np.interp(grid, t, y), np.ones(n) / n, mode="same")


def find_offset(t_opt, w_opt, t_imu, w_imu):
    """(match, offset) such that OptiTrack time = IMU time + offset.

    In essence, this function looks at the ang. vel. of both signals, that should be the same, 
    and finds the time offset that maximizes their correlation.

    Unlike compare_imu.py this matches |w| over the WHOLE IMU log (cross-correlation),
    so hand movements before the test can't be mistaken for the start of the motion.
    """
    g_opt = np.arange(t_opt[0], t_opt[-1], 1 / FS)
    g_imu = np.arange(t_imu[0], t_imu[-1], 1 / FS)
    s_opt = smooth_on_grid(t_opt, np.linalg.norm(w_opt, axis=1), g_opt)
    s_imu = smooth_on_grid(t_imu, np.linalg.norm(w_imu, axis=1), g_imu)

    # 1. coarse: cross-correlation of the two |w| signals
    a, b = s_opt - s_opt.mean(), s_imu - s_imu.mean()
    c = correlate(a, b, mode="full", method="fft")
    lag = correlation_lags(len(a), len(b))[np.argmax(c)]
    guess = g_opt[0] - g_imu[0] + lag / FS

    # 2. fine: correlation coefficient where the IMU log overlaps the take
    best = (-1.0, guess)
    for off in np.arange(guess - 0.1, guess + 0.1, 1 / FS):
        ok = (g_imu + off >= g_opt[0]) & (g_imu + off <= g_opt[-1])
        if ok.sum() < FS:
            continue
        r = np.corrcoef(s_imu[ok], np.interp(g_imu[ok] + off, g_opt, s_opt))[0, 1]
        if r > best[0]:
            best = (r, off)
    return best


def fit_mount(w_imu, w_opt):
    """Rotation matrix A with w_opt ~ A @ w_imu (Kabsch). A turns IMU axes into rigid-body axes.
    
    Kabsch algorithm is a method for calculating the optimal rotation matrix that minimizes the 
    RMSD between two paired sets of points.
    """
    H = w_imu.T @ w_opt
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


# --- Pairing a take with its IMU log ---------------------------------------------
def _take_time(path):
    m = re.search(r"Take (\d{4}-\d{2}-\d{2}) (\d{1,2})\.(\d{2})\.(\d{2}) (AM|PM)", Path(path).name)
    return datetime.strptime(" ".join(m.groups()), "%Y-%m-%d %I %M %S %p") if m else None


def _imu_time(path):
    m = re.search(r"(\d{8})_(\d{6})", Path(path).name)
    return datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S") if m else None


def imu_candidates(take, take_len=None):
    """IMU logs of the same day whose file time lies close to the end of the take.

    Paired on time only: the IMU folder/file names don't follow the OptiTrack folder names
    (e.g. 27_10: "smallsine_fn" vs "small_sine_fn", all logs named "sequence_balanced_*").
    Logs copied into several folders are counted once.
    take_len : length of the take [s]. Given: logs within END_RANGE of the take end (fallback:
               PAIR_RANGE after the take start, if none is there). None: PAIR_RANGE only.
    """
    take = Path(take)
    day = [p for p in take.parts if re.fullmatch(r"\d\d_\d\d", p)][-1]      # e.g. "09_10"
    files = sorted({f.name: f for f in (IMU_ROOT / day).rglob("*.csv")}.values())
    t_take = _take_time(take)
    if t_take is None:
        return files
    lag = {f: (_imu_time(f) - t_take).total_seconds() for f in files if _imu_time(f)}   # after the take start
    if take_len is not None:
        near_end = [f for f, s in lag.items() if END_RANGE[0] <= s - take_len <= END_RANGE[1]]
        if near_end:
            return near_end
    return [f for f, s in lag.items() if PAIR_RANGE[0] <= s <= PAIR_RANGE[1]]


# --- Gravity-referenced tilt -------------------------------------------------------
UP = np.array([0.0, 1.0, 0.0])      # Motive is Y-up


def signed_tilt(normal_w, axis_w):
    """Signed angle [rad] from vertical to normal_w, about axis_w (all in world, per frame)."""
    n = normal_w * np.sign(normal_w @ UP)[:, None]          # make the normal point up
    up = UP - (axis_w @ UP)[:, None] * axis_w                # vertical, projected perpendicular to the axis
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    return np.arctan2(np.einsum("ij,ij->i", np.cross(up, n), axis_w), np.einsum("ij,ij->i", up, n))


# --- Main ---------------------------------------------------------------------------
def imu_offsets(take, imu_file=None, verbose=True, return_info=False, hinges=HINGES, axes=None):
    """zero_offsets for load_q: {"q2": .., "q3": ..} [rad], from the IMU baseline.

    take        : Motive CSV.
    imu_file    : IMU log; None -> picked automatically (best sync match among candidates).
    hinges      : same hinges (signs) as passed to load_q, see mocap_to_q.with_signs.
    axes        : fixed hinge axes (hinge_axes.load_axes), the SAME as passed to load_q.
                  None = fit the axes from this take (old behaviour, unreliable when the
                  ring hardly moves, see the module docstring).
    return_info : also return a dict with the baseline window and the start of actuation
                  (take time [s]), the IMU log and the sync offset.
    """
    _, rb = load_take(take)
    t_opt = rb["time"].to_numpy()
    R_frame, R_outer = get_rotation(rb, "Frame"), get_rotation(rb, "OuterRing")
    R_inner, R_pend = get_rotation(rb, "InnerRing"), get_rotation(rb, "Pendulum")
    w_opt = body_rate(R_frame.inv() * R_pend, t_opt)        # pendulum rate in its own axes

    # 1. pair + sync
    cands = [Path(imu_file)] if imu_file else imu_candidates(take, take_len=t_opt[-1] - t_opt[0])
    if not cands:
        raise FileNotFoundError(f"No IMU log found for {Path(take).name} under {IMU_ROOT}")
    best = None
    for f in cands:
        imu = load_imu(f)
        gyro = np.radians(imu[["gyro_x_dps", "gyro_y_dps", "gyro_z_dps"]].to_numpy())
        match, off = find_offset(t_opt, w_opt, imu["t_s"].to_numpy(), gyro)
        if best is None or match > best[0]:
            best = (match, off, f, imu, gyro)
    match, off, imu_file, imu, gyro = best
    t_imu = imu["t_s"].to_numpy() + off                     # IMU time on the OptiTrack clock

    # 2. baseline window, on the OptiTrack clock
    base = (imu["phase"] == "baseline").to_numpy()
    tb0, tb1 = t_imu[base][[0, -1]]
    win = (t_opt >= tb0) & (t_opt <= tb1)
    if win.sum() < 10:
        raise RuntimeError(f"IMU baseline ({tb0:.1f}-{tb1:.1f} s) is not inside the take")

    # 3. Motive angles (relative to frame 0, as load_q gives them without offsets)
    axes = axes or {}
    ang = joint_angles(rb, hinges, zero_offsets={}, axes=axes)
    q2_m, q3_m = ang.loc[win, "q2"].mean(), ang.loc[win, "q3"].mean()

    # 4. hinge axes: q2 axis in InnerRing frame, q3 axis in Pendulum frame and in InnerRing frame
    #    (fixed axes if given, otherwise fitted from this take)
    rel2 = R_outer.inv() * R_inner
    rel3 = R_inner.inv() * R_pend
    _, _, ax2 = hinge_angle(rel2, hinges["q2"][2], axis=axes.get("q2"))
    _, sw3, ax3 = hinge_angle(rel3, hinges["q3"][2], axis=axes.get("q3"))
    if axes.get("q3_parent") is not None:
        ax3_I = np.asarray(axes["q3_parent"], dtype=float)
    else:
        ax3_I = np.median(rel3[np.degrees(sw3) < 5].apply(ax3), axis=0)
    ax3_I = ax3_I / np.linalg.norm(ax3_I)
    normal_I = np.cross(ax2, ax3_I)                          # ring-plane normal (model B.z), InnerRing frame
    normal_I /= np.linalg.norm(normal_I)

    Ri = R_inner[win]
    n_w, a2_w, a3_w = Ri.apply(normal_I), Ri.apply(ax2), Ri.apply(ax3_I)

    # 5. q2: tilt of the ring plane about the q2 hinge
    s2, s3 = hinges["q2"][3], hinges["q3"][3]
    q2_true = s2 * signed_tilt(n_w, a2_w).mean()

    # 6. q3: IMU roll, sign from how the pendulum hinge sits in the IMU axes
    fit = (t_opt >= tb1) & (t_opt <= tb1 + SYNC_WINDOW)     # first seconds of actuation
    gyro_i = np.column_stack([np.interp(t_opt[fit], t_imu, gyro[:, k]) for k in range(3)])
    A = fit_mount(gyro_i, w_opt[fit])                       # IMU axes -> Pendulum body axes
    ax3_imu = A.T @ ax3                                      # pendulum hinge in IMU axes
    mount_deg = np.degrees(np.arccos(abs(ax3_imu[0])))       # roll is about the IMU x-axis
    s_roll = np.sign(ax3_imu[0])

    roll = np.radians(imu.loc[base, "roll_deg"].mean())
    ring_tilt_3 = signed_tilt(n_w, a3_w).mean()              # ring tilt about the pendulum hinge (~0)
    q3_true = s3 * (s_roll * roll - ring_tilt_3)

    offs = {"q2": q2_true - q2_m, "q3": q3_true - q3_m}

    if verbose:
        still_q = np.degrees(ang.loc[win, ["q2", "q3"]].std()).max()
        still_g = np.degrees(np.linalg.norm(gyro[base], axis=1)).mean()
        print(f"IMU log: {Path(imu_file).name}   sync match {match:.2f}, offset {off:.2f} s")
        print(f"Baseline window {tb0:.2f} - {tb1:.2f} s (take time): "
              f"Motive std {still_q:.2f} deg, IMU |gyro| {still_g:.1f} deg/s")
        print(f"  q2: true {np.degrees(q2_true):6.2f} deg, Motive {np.degrees(q2_m):6.2f} deg"
              f" -> offset {np.degrees(offs['q2']):6.2f} deg")
        print(f"  q3: true {np.degrees(q3_true):6.2f} deg, Motive {np.degrees(q3_m):6.2f} deg"
              f" -> offset {np.degrees(offs['q3']):6.2f} deg"
              f"   (IMU roll {np.degrees(roll):.2f}, pitch {imu.loc[base, 'pitch_deg'].mean():.2f},"
              f" ring tilt about hinge {np.degrees(ring_tilt_3):.2f})")
        print(f"  mount: IMU roll axis is {mount_deg:.1f} deg from the pendulum hinge")
        if match < 0.8:
            print("  WARNING: low sync match, the IMU log may not belong to this take")
        if mount_deg > MAX_MOUNT_DEG:
            print(f"  WARNING: IMU roll axis more than {MAX_MOUNT_DEG} deg off the hinge, roll != q3")
    if return_info:
        info = {"baseline": (tb0, tb1), "t_actuation": tb1, "imu_file": Path(imu_file),
                "sync_offset": off, "sync_match": match}
        return offs, info
    return offs


if __name__ == "__main__":
    # Offsets for all takes of one day / test type, as a check.
    folder = paths.OPTITRACK / "09_10" / "Constant_Effort"
    rows = []
    for take in sorted(folder.rglob("*.csv")):
        print(f"\n=== {take.parent.name} / {take.name}")
        try:
            o = imu_offsets(take)
            rows.append((take.parent.name, take.name, np.degrees(o["q2"]), np.degrees(o["q3"])))
        except Exception as ex:
            print("  failed:", ex)
    print("\n" + pd.DataFrame(rows, columns=["folder", "take", "q2 offset [deg]", "q3 offset [deg]"])
          .round(2).to_string(index=False))

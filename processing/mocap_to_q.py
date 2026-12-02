"""
Bridge between the OptiTrack processing code (Data Processing folder) and the simulation.

Turns one Motive take into the generalized coordinates of the model:
    q1 : outer ring about the vertical          (Frame     -> OuterRing)
    q2 : inner ring about the outer-ring hinge  (OuterRing -> InnerRing)
    q3 : pendulum about the inner-ring hinge    (InnerRing -> Pendulum)
plus their filtered first and second time derivatives.

Loading and gap filling is done by optitrack_io.load_take, filtering uses the same
Butterworth settings as kinematics.py.

Usage in the notebook:

    from mocap_to_q import load_q, make_input
    kin = load_q(path)              # time, q1..q3, u1..u3, ud1..ud3, swing1..swing3
    q3_in = make_input(kin)         # q3_in(t) -> [q3, u3, ud3]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R


# Now we can import the processing code, which depends on numpy, pandas and scipy.

from optitrack_io import load_take            # noqa: E402  (import after the sys.path change)
from kinematics import CUTOFF_HZ, ORDER       # noqa: E402


# --- SETTINGS -------------------------------------------------------------
# One entry per generalized coordinate: (parent body, child body, approximate hinge axis, sign).
#   The hinge axis is given in the CHILD's Motive body frame. Motive places the body axes
#   wherever the markers happen to be, so the axis is not a clean x, y or z. It is refined
#   from the data (see hinge_angle); the approximate axis only fixes which way is positive.
#   Measured on Sinusoid/A_1, Take 2026-10-08 02.41.04 PM:
#       OuterRing: [-0.003, -1.000,  0.003]
#       InnerRing: [-0.035,  0.003,  0.999]
#       Pendulum:  [-0.142,  0.056, -0.988]
#   sign: +1 or -1, to match the positive direction of the model (A = Rz(q1), B = Rx(q2) in
#   V12 (Rx(-q2) in V7-V11), C = Ry(q3)). q1 is checked: Motive is Y-up, so +Y of the outer
#   ring is +N.z.
#
#   q2 / q3 sign history (2026-10-27/28), V12:
#     - Model frames: B.z up at rest, B.y toward the pendulum (S at +e*B.y), B.x = B.y x B.z.
#       So +q2 = right-hand about +B.x, +q3 = right-hand about +B.y. The q2 and q3 signs must
#       therefore be consistent with ONE right-handed frame; they cannot be chosen separately.
#     - 10-27: axis check on the fitted hinge axes -> q3 flipped to -1 (relative to q2).
#     - 10-28: comparing with the video, q2 looked mirrored, so V12 was changed from
#       Rx(-q2) to Rx(q2) (with HINGES q2 = -1). A video check said q3 = -1 is right.
#     - But then the simulated q2 responded exactly opposite to the measured q2, so HINGES q2
#       was set to +1. With the V12 model this gives the same data-to-model mapping as the
#       original Rx(-q2) with q2 = -1, which also agrees with the 10-27 axis check.
#       The video judgment of the q2 direction and the dynamic response disagree; the dynamic
#       response is used. Open: check that the simulated q1 also responds in the measured
#       direction (if q1 is ALSO flipped, the problem is in q3 or the pendulum side instead),
#       and a world-frame check: signed q3 axis toward the pendulum, signed q2 axis = q3 axis x up.
#     - V7-V11 still use Rx(-q2): with q2 = +1 here their q2 is mirrored.
HINGES = {
    "q1": ("Frame",     "OuterRing", (0.0, 1.0, 0.0),  +1),
    "q2": ("OuterRing", "InnerRing", (0.0, 0.0, 1.0),  +1),
    "q3": ("InnerRing", "Pendulum",  (0.0, 0.0, 1.0), -1),
}


def with_signs(signs, hinges=HINGES):
    """Copy of hinges with the signs replaced, e.g. with_signs({"q3": +1}).

    Coordinates that are not in signs keep their sign from hinges. Pass the result to both
    load_q and imu_offsets, so the measured angles and the offsets use the same signs.
    """
    return {name: (parent, child, axis_ref, signs.get(name, sign))
            for name, (parent, child, axis_ref, sign) in hinges.items()}

# Frames where a joint rotates more than this about any axis OTHER than its hinge are
# tracking glitches (marker swaps). They are removed and filled by interpolation.
MAX_SWING_DEG = 5.0


def get_rotation(rb, body):
    """All quaternions of one body as a scipy Rotation object (same as plot_angles.py)."""
    quats = rb[[f"{body}_qx", f"{body}_qy", f"{body}_qz", f"{body}_qw"]].to_numpy()
    return R.from_quat(quats)


def hinge_angle(rel, axis_ref, ref_idx=0, axis=None):
    """Rotation angle of a joint about its hinge axis.

    Parameters
    ----------
    rel : (Relative) Rotation, length N - child relative to parent, for every frame.
    axis_ref : (3,) - approximate hinge axis in the child body frame; only its direction
        (which way is positive) is used, the exact axis is fitted from the data.
    ref_idx : int - frame that counts as angle zero.
    axis : (3,) or None - FIXED hinge axis in the child body frame (2026-11-13, see
        hinge_axes.py). None = fit the axis from this take's data (the old behaviour).
        The per-take fit is unreliable when the joint hardly moves in the take (a few
        degrees): the rotation is then mostly marker noise and the fitted axis can be
        tens of degrees off. A fixed axis, fitted once from takes where the joint moves a
        lot, avoids that. Its sign is still aligned with axis_ref.

    Returns
    -------
    angle : (N,) wrapped angle about the hinge [rad], in (-pi, pi]
    swing : (N,) rotation about all other axes [rad], ~0 for a clean hinge
    axis  : (3,) fitted hinge axis
    """
    # 1. motion relative to the reference frame, so the angle starts at zero there
    d = rel[ref_idx].inv() * rel

    # 2. fit the hinge axis: all rotation vectors should lie along one line.
    #    The first singular vector is that line; flip it to point along axis_ref.
    #    (skipped when a fixed axis is given)
    if axis is None:
        _, _, vt = np.linalg.svd(d.as_rotvec(), full_matrices=False)
        axis = vt[0]
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    # Check the sign of the axis: it should point in the same direction as axis_ref.
    # If it doesn't, we flip it by multiplying by -1. This ensures that the hinge axis is oriented correctly.
    axis = axis * np.sign(axis @ np.asarray(axis_ref, dtype=float))

    # 3. twist angle about the axis (swing-twist decomposition of the quaternion).
    #    Unlike Euler angles this works for any orientation of the Motive body axes.
    #   q[:, :3]  =columns 0,1,2 → the vector part (x, y, z) of every frame, shape (N, 3)
    q = d.as_quat()                                       # x, y, z, w
    angle = 2 * np.arctan2(q[:, :3] @ axis, q[:, 3])      
    angle = np.angle(np.exp(1j * angle))                  # wrap to (-pi, pi]. this avoids flips between, for exanple, -300 and 60 degrees. 

    # 4. what is left after removing the twist is the swing (off-axis rotation)
    swing = (d * R.from_rotvec(-np.outer(angle, axis))).magnitude()
    return angle, swing, axis


def joint_angles(rb, hinges=HINGES, zero_offsets=None, max_swing_deg=MAX_SWING_DEG, ref_idx=0, axes=None):
    """Generalized coordinates q1, q2, q3 [rad] for every frame of a take.

    Parameters
    ----------
    rb : DataFrame from optitrack_io.load_take
    zero_offsets : dict, e.g. {"q2": 0.05} [rad] - model angle of the reference frame.
        The angles are measured from frame ref_idx, so this is only needed when the setup
        was NOT in the model's zero pose there (q2 = 0: inner ring level,
        q3 = 0: pendulum hanging down). An offset in q1 does not change the dynamics.
    max_swing_deg : frames with more off-axis rotation than this are treated as glitches.
    axes : dict or None - fixed hinge axes {"q1": (3,), "q2": (3,), "q3": (3,)} in the child
        body frames (hinge_axes.load_axes). None or a missing key = fit per take (old).

    Returns
    -------
    ang : DataFrame - time, q1..q3 [rad], swing1..swing3 [deg], bad1..bad3 (glitch flags)
    """
    zero_offsets = zero_offsets or {}
    axes = axes or {}
    t = rb["time"].to_numpy()
    ang = pd.DataFrame({"time": t})

    for i, (name, (parent, child, axis_ref, sign)) in enumerate(hinges.items(), start=1):
        rel = get_rotation(rb, parent).inv() * get_rotation(rb, child) # Relative rotation of child w.r.t. parent. For exapmple, Outer Ring to Frame.
        angle, swing, _ = hinge_angle(rel, axis_ref, ref_idx, axis=axes.get(name))

        # remove glitch frames before unwrapping, so a single bad frame can't add a full turn
        bad = np.degrees(swing) > max_swing_deg
        good = ~bad
        q = np.unwrap(angle[good])
        q = np.interp(t, t[good], q)

        ang[name] = sign * q + zero_offsets.get(name, 0.0)  # flip sign to match the model, add offset if any
        ang[f"swing{i}"] = np.degrees(swing)
        ang[f"bad{i}"] = bad
        if bad.any():
            print(f"{name}: {bad.sum()} glitch frames (swing > {max_swing_deg} deg) interpolated")
    return ang


def angle_kinematics(ang, cutoff_hz=CUTOFF_HZ, order=ORDER):
    """Filtered angles, angular velocities and accelerations (recipe of kinematics.differentiate).

    Returns
    -------
    kin : DataFrame - time, q1..q3 (filtered) [rad], u1..u3 [rad/s], ud1..ud3 [rad/s²],
          plus the swing / bad columns of ang.
    """
    t = ang["time"].to_numpy()
    fs = 1 / np.median(np.diff(t))
    b, a = butter(order, cutoff_hz / (fs / 2))

    kin = ang.copy()
    for i in (1, 2, 3):
        q = filtfilt(b, a, ang[f"q{i}"].to_numpy())
        u = np.gradient(q, t)
        kin[f"q{i}"] = q
        kin[f"u{i}"] = u
        kin[f"ud{i}"] = np.gradient(u, t)
    return kin


def load_q(path, hinges=HINGES, zero_offsets=None, cutoff_hz=CUTOFF_HZ,
           max_swing_deg=MAX_SWING_DEG, axes=None):
    """Motive CSV -> DataFrame with time, q1..q3, u1..u3, ud1..ud3 (rad based).

    axes : fixed hinge axes (hinge_axes.load_axes), None = fit per take (old behaviour).
    """
    _, rb = load_take(path)
    ang = joint_angles(rb, hinges, zero_offsets, max_swing_deg, axes=axes)
    kin = angle_kinematics(ang, cutoff_hz)
    kin.attrs["raw"] = ang            # unfiltered angles, for plotting raw vs filtered
    return kin


def make_input(kin, i=3):
    """Prescribed-coordinate input for the ODE: f(t) -> np.array([q_i, u_i, ud_i]).

    Linear interpolation between the (already filtered) samples.
    """
    t = kin["time"].to_numpy()
    cols = [kin[f"q{i}"].to_numpy(), kin[f"u{i}"].to_numpy(), kin[f"ud{i}"].to_numpy()]

    def q_in(ti):
        return np.array([np.interp(ti, t, c) for c in cols])
    return q_in


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    import paths
    path = paths.OPTITRACK / "27_10" / "balanced" / "smallsine_slow" / "Take 2026-10-27 11.47.12 AM.csv"
    kin = load_q(path)
    raw = kin.attrs["raw"]
    print(kin[["q1", "q2", "q3", "u3", "ud3", "swing1", "swing2", "swing3"]].describe().round(2))

    fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    for i in (1, 2, 3):
        c = f"C{i - 1}"                                   # same color for raw and filtered
        axs[0].plot(raw["time"], np.degrees(raw[f"q{i}"]), color=c, lw=2.5, alpha=0.3, label =f"raw q{i}")
        axs[0].plot(kin["time"], np.degrees(kin[f"q{i}"]), color=c, lw=0.8, label=f"q{i}")
        axs[1].plot(kin["time"], np.degrees(kin[f"u{i}"]), color=c, lw=0.8, label=f"u{i}")
        axs[3].plot(kin["time"], kin[f"swing{i}"], color=c, lw=0.6, label=f"swing{i}")
    axs[2].plot(kin["time"], np.degrees(kin["ud3"]), color="C2", lw=0.8, label="ud3")
    for ax, lab in zip(axs, ["angle [deg]", "rate [deg/s]", "acc [deg/s²]", "off-axis [deg]"]):
        ax.set_ylabel(lab); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=8)
    axs[-1].set_xlabel("time [s]")
    fig.tight_layout()
    plt.show()
    
    # What the filter removed (raw - filtered). In the angle plot above this is too small to see,
    # because the angles span hundreds of degrees and the noise is a fraction of a degree.
    fig, axs = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    for ax, i in zip(axs, (1, 2, 3)):
        ax.plot(kin["time"], np.degrees(raw[f"q{i}"] - kin[f"q{i}"]), color=f"C{i - 1}", lw=0.6)
        ax.set_ylabel(f"q{i} removed [deg]"); ax.grid(alpha=0.3)
    axs[0].set_title("raw - filtered", loc="left")
    axs[-1].set_xlabel("time [s]")
    fig.tight_layout()
    plt.show()
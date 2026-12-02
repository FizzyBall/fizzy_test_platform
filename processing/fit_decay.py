"""
Fit friction to the free decays, in two ways. Press Run.

1. Viscous only: dw/dt = -b*w, with b [1/s] = viscous friction / inertia.

    Yaw (spins down):   the speed follows       w(t)    = A * exp(-b * t)
    Pitch (swings):     the swing peaks follow  peak(t) = A * exp(-b * t / 2)

The /2 for pitch: a swing's energy is also stored as height, where friction can't
reach it. Its energy therefore decays as exp(-b*t), and the peak speed, which goes
with the square root of the energy, as exp(-b*t/2).

2. Coulomb + viscous: dw/dt = -a*sign(w) - b*w, with a = Coulomb friction / inertia.

    Yaw:    w(t)    = (A + a/b) * exp(-b * t) - a/b
    Pitch:  peak(t) = (A + k) * exp(-b * t / 2) - k,   with k = 4*a / (pi*b)

The 4/pi for pitch: averaged over a sine-like swing, the speed is 2/pi of its peak.
Set a = 0 and these become the viscous curves. Inside this file a is in deg/s^2,
because the data is in deg/s; the printout also gives rad/s^2 (use that with J).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
import paths

# =============================================================================
# SETTINGS
# =============================================================================
DATA = paths.DECAY
FOLDERS = {"yaw": DATA / "decay_yaw" / "Yaw_1", "pitch": DATA / "decay_roll"}   # recorded under the old name
GYRO = {"yaw": "gyro_z_dps", "pitch": "gyro_y_dps"}      # the gyro axis of each joint

BIAS_S = 5.0        # s; the gyro bias is measured over the end of the run (rig at rest)
SKIP_S = 0.2        # s; skip this long after the highest speed, so the hand is off
STOP_DPS = 2.0      # deg/s; the fit ends at the last moment the speed is above this
# =============================================================================


def load_decay(path, axis):
    """Returns time [s, 0 at the start of the decay] and speed [deg/s] of one file:
    t, w for the free decay (what is fitted), and t_all, w_all from the start of the
    decay to the end of the recording (to also show the rest after it has stopped)."""
    data = pd.read_csv(path, comment="#")
    t = data["t_s"].to_numpy()
    w = data[GYRO[axis]].to_numpy()

    # 1. remove the gyro bias: at the end of the run the rig is at rest
    w = w - w[t > t[-1] - BIAS_S].mean()

    # 2. keep only the free decay
    start = t[np.argmax(np.abs(w))] + SKIP_S
    if axis == "yaw":       # first moment it has stopped (it can creep back afterwards)
        stop = t[(t > start) & (np.abs(w) < STOP_DPS)][0]
    else:                   # a swing crosses zero all the time, so use the last moving moment
        stop = t[np.abs(w) > STOP_DPS][-1]
    keep = (t >= start) & (t <= stop)
    after_start = t >= start
    return t[keep] - start, w[keep], t[after_start] - start, w[after_start]


def yaw_curve(t, A, b):
    return A * np.exp(-b * t)


def pitch_curve(t, A, b):
    return A * np.exp(-b * t / 2)


def yaw_curve_both(t, A, a, b):
    return (A + a / b) * np.exp(-b * t) - a / b


def pitch_curve_both(t, A, a, b):
    k = 4 * a / (np.pi * b)
    return (A + k) * np.exp(-b * t / 2) - k


def fit_yaw(t, w):
    """Fit all samples with both models. Returns their parameters and rms errors."""
    w = np.abs(w)

    # 1. viscous only
    (A, b), _ = curve_fit(yaw_curve, t, w, p0=[w[0], 0.1])
    error = yaw_curve(t, A, b) - w

    # 2. Coulomb + viscous (the bounds keep a and b positive, and b from dividing by 0)
    (A2, a2, b2), _ = curve_fit(yaw_curve_both, t, w, p0=[w[0], 10, 0.1],
                                bounds=([0, 0, 1e-6], np.inf))
    error2 = yaw_curve_both(t, A2, a2, b2) - w

    return dict(A=A, b=b, rms=np.sqrt(np.mean(error ** 2)),
                A2=A2, a2=a2, b2=b2, rms2=np.sqrt(np.mean(error2 ** 2)))


def fit_pitch(t, w):
    """Fit only the peaks of the swing, with both models. Also returns the frequency."""
    # abs(w): a peak on every half swing. distance: 0.25 s, so noise is not a peak.
    dt = np.median(np.diff(t))
    peaks, _ = find_peaks(np.abs(w), distance=int(0.25 / dt), height=STOP_DPS)
    t_peaks, w_peaks = t[peaks], np.abs(w[peaks])

    # 1. viscous only
    (A, b), _ = curve_fit(pitch_curve, t_peaks, w_peaks, p0=[w_peaks[0], 0.1])
    error = pitch_curve(t_peaks, A, b) - w_peaks

    # 2. Coulomb + viscous
    (A2, a2, b2), _ = curve_fit(pitch_curve_both, t_peaks, w_peaks, p0=[w_peaks[0], 10, 0.1],
                                bounds=([0, 0, 1e-6], np.inf))
    error2 = pitch_curve_both(t_peaks, A2, a2, b2) - w_peaks

    frequency = 1 / (2 * np.mean(np.diff(t_peaks)))     # peaks are half a period apart
    return dict(A=A, b=b, rms=np.sqrt(np.mean(error ** 2)),
                A2=A2, a2=a2, b2=b2, rms2=np.sqrt(np.mean(error2 ** 2)),
                frequency=frequency, t_peaks=t_peaks, w_peaks=w_peaks)


def fit_all():
    """Fit every run. Returns {axis: list of runs}, each run a dict with its results."""
    results = {}
    for axis, fit in (("yaw", fit_yaw), ("pitch", fit_pitch)):
        results[axis] = []
        print(f"\n=== {axis} ===")
        for path in sorted(FOLDERS[axis].glob("*.csv")):
            t, w, t_all, w_all = load_decay(path, axis)
            run = fit(t, w)
            run.update(file=path.name, t=t, w=w, t_all=t_all, w_all=w_all)
            results[axis].append(run)
            extra = f"   f = {run['frequency']:.2f} Hz" if axis == "pitch" else ""
            print(f"  {path.stem[-16:]}   viscous: b = {run['b']:.4f}, rms = {run['rms']:5.1f} deg/s"
                  f"   |   both: a = {run['a2']:5.1f} deg/s^2, b = {run['b2']:.4f}, rms = {run['rms2']:5.1f} deg/s"
                  f"   |   decay {t[-1]:.1f} s{extra}")

        runs = results[axis]
        b = [run["b"] for run in runs]
        a2 = [run["a2"] for run in runs]
        b2 = [run["b2"] for run in runs]
        print(f"  Viscous only:      b = {np.mean(b):.4f} +/- {np.std(b, ddof=1):.4f} 1/s (SD, {len(b)} runs)")
        print(f"  Coulomb + viscous: b = {np.mean(b2):.4f} +/- {np.std(b2, ddof=1):.4f} 1/s,"
              f"  a = {np.mean(a2):.1f} +/- {np.std(a2, ddof=1):.1f} deg/s^2"
              f" = {np.radians(np.mean(a2)):.3f} +/- {np.radians(np.std(a2, ddof=1)):.3f} rad/s^2")
    return results


if __name__ == "__main__":
    fit_all()

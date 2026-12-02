"""
Plot one decay per axis with its friction fits, for an IEEE two-column paper or thesis.
Press Run. Saves figures/decay_fit_coulomb.pdf and .png (paper Fig. 12): the measured decay with the
Coulomb + viscous fit. make_figure() can also draw the viscous-only fit (show_viscous=True).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

import plot_style as ps
import paths
from fit_decay import DATA, fit_all, pitch_curve, pitch_curve_both, yaw_curve, yaw_curve_both

RUNOUT_S = 5.0              # s; also show this long after the rig has stopped

# Moment of inertia about each hinge [kg m^2], from the model in SimCode/V16_RodHolders.ipynb (J_FIT,
# mass matrix at q = 0: yaw in the balanced session, pitch in the unbalanced session).
# The fit gives friction / inertia; times J this becomes the c_n and f_n of the thesis.
J = {"yaw": 3.5045e-3, "pitch": 1.6401e-3}
# V15 (old, typed in): "q1": 3.274e-3, "q2": 1.396e-3
HINGE = {"yaw": 1, "pitch": 2}      # hinge number n in c_n, f_n

HEIGHT = 4.0                # inch
# Width, fonts, colours and lines come from plot_style.py


def median_run(runs):
    """The run with the middle value of b, as the representative one."""
    return sorted(runs, key=lambda run: run["b"])[len(runs) // 2]


def print_constants(results):
    """The friction constants for the text: mean +/- SD over the runs."""
    for axis, runs in results.items():
        n = HINGE[axis]
        values = {
            f"c_{n} viscous only       [mN m s/rad]": [run["b"] * J[axis] * 1e3 for run in runs],
            f"c_{n} Coulomb + viscous  [mN m s/rad]": [run["b2"] * J[axis] * 1e3 for run in runs],
            f"f_{n} Coulomb + viscous  [mN m]      ": [np.radians(run["a2"]) * J[axis] * 1e3 for run in runs],  # deg -> rad
        }
        for name, x in values.items():
            mean, sd = np.mean(x), np.std(x, ddof=1)
            print(f"{axis:6s} {name}: {mean:.3f} +/- {sd:.3f}  ({100 * sd / mean:.1f} %)")


def averaged_curve(curve, t, t_fit, w_fit, *params):
    """The model with the mean friction parameters of all runs (params), on the time axis t.
    Only the starting speed A is fitted to the run shown, so the curve starts where it starts."""
    (A,), _ = curve_fit(lambda t, A: curve(t, A, *params), t_fit, w_fit, p0=[w_fit[0]])
    return curve(t, A, *params)


def mean_of(runs, key):
    return np.mean([run[key] for run in runs])


def with_runout(run):
    """Time and speed from the start of the decay to RUNOUT_S after the stop.
    The speed is made positive at the start, so a creep back after the stop stays visible."""
    keep = run["t_all"] <= run["t"][-1] + RUNOUT_S
    return run["t_all"][keep], run["w_all"][keep] * np.sign(run["w_all"][0])


def make_figure(results, show_viscous, show_both, name):
    """One figure with (a) yaw and (b) pitch, with the viscous and/or the Coulomb + viscous fit."""
    both_style = ps.MODEL2 if show_viscous else ps.MODEL      # second style only if both models are shown
    fig, (ax_yaw, ax_pitch) = plt.subplots(2, 1, figsize=(ps.WIDTH, HEIGHT), layout="constrained")

    # (a) yaw: the speed itself, with the averaged model(s) through it
    runs = results["yaw"]
    run = median_run(runs)
    t, w = with_runout(run)
    t_fit, w_fit = run["t"], np.abs(run["w"])        # the part of this run that was fitted
    ax_yaw.plot(t, w, **ps.MEASURED, label="Measured")
    if show_viscous:
        viscous = averaged_curve(yaw_curve, t, t_fit, w_fit, mean_of(runs, "b"))
        ax_yaw.plot(t, viscous, **ps.MODEL, label="Viscous")
    if show_both:
        both = averaged_curve(yaw_curve_both, t, t_fit, w_fit, mean_of(runs, "a2"), mean_of(runs, "b2"))
        both = np.maximum(both, 0)                                                  # Coulomb: stays stopped at 0
        ax_yaw.plot(t, both, **both_style, label="Coulomb + viscous")
    ax_yaw.set_title(r"(a) Yaw, $u_1$", loc="left", fontsize=ps.FONT)
    ax_yaw.set_ylabel(r"$u_1$ (deg/s)")

    # (b) pitch: the swing, with the averaged model(s) along its peaks (top and bottom)
    runs = results["pitch"]
    run = median_run(runs)
    t, w = with_runout(run)
    t_fit, w_fit = run["t_peaks"], run["w_peaks"]    # pitch is fitted on the peaks
    ax_pitch.plot(t, w, **ps.MEASURED)
    if show_viscous:
        viscous = averaged_curve(pitch_curve, t, t_fit, w_fit, mean_of(runs, "b"))
        ax_pitch.plot(t, viscous, **ps.MODEL)
        ax_pitch.plot(t, -viscous, **ps.MODEL)
    if show_both:
        both = averaged_curve(pitch_curve_both, t, t_fit, w_fit, mean_of(runs, "a2"), mean_of(runs, "b2"))
        both = np.maximum(both, 0)                                                  # peaks stop at 0
        ax_pitch.plot(t, both, **both_style)
        ax_pitch.plot(t, -both, **both_style)
    ax_pitch.set_title(r"(b) Pitch, $u_2$", loc="left", fontsize=ps.FONT)
    ax_pitch.set_ylabel(r"$u_2$ (deg/s)")

    for ax in (ax_yaw, ax_pitch):
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, ax.lines[0].get_xdata()[-1])
        ax.grid(**ps.GRID)
    ax_pitch.yaxis.set_major_locator(plt.MultipleLocator(250))
    fig.align_ylabels()
    fig.legend(loc="outside upper right", ncol=2, **ps.LEGEND)      # one legend for both panels

    for ext in ("pdf", "png"):
        path = paths.FIGURES / f"{name}.{ext}"
        fig.savefig(path, dpi=600)
        print(f"Saved {path}")
    plt.close(fig)


results = fit_all()
print_constants(results)
make_figure(results, show_viscous=False, show_both=True, name="decay_fit_coulomb")

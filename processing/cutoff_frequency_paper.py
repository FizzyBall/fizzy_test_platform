"""
Fig. 16 and the numbers of Appendix A, made with frequency_analysis.py without its picker window.

frequency_analysis.py is the interactive tool (tick takes, press Plot, Export figure). This script runs its own
analysis (draw) and paper export (export) for fixed take lists:
  1. the 15 runs that are compared with the simulation (Table II): Fig. 16, 99 % / 99.9 % power, upper limit;
  2. each input on its own (the five folders of these runs): range of the lower and upper limits;
  3. the up-down test of 9 Oct, which has the highest frequencies of all tests;
  4. the same per input as in 2, for the joint angle phi instead of the pendulum position.
     Signal settings for this check: angle of the Pendulum relative to the InnerRing about Y (Euler YXZ).
     These settings are not stored in the original script; they are the ones that reproduce the paper's range.
Press Run. Saves figures/psd_cutoff.pdf and .png.
"""
import contextlib
import io
from pathlib import Path

from matplotlib.figure import Figure

import frequency_analysis as fa
import paths

# The 15 runs of Table II, per input (folder below data/OptiTrack -> take times)
RUNS = {
    "27_10/balanced/swing150":          ["11.41.19 AM", "11.42.00 AM", "11.42.41 AM"],
    "27_10/balanced/rotate180":         ["11.38.30 AM", "11.39.22 AM", "11.40.14 AM"],
    "27_10/unbalanced/swing150":        ["02.27.13 PM", "02.27.54 PM", "02.28.34 PM"],
    "27_10/balanced/smallsine_slow":    ["11.46.19 AM", "11.47.12 AM", "11.48.05 AM"],
    "27_10/unbalanced/small_sine_slow": ["02.17.21 PM", "02.18.15 PM", "02.19.10 PM"],
}
TAKES = {folder: [Path(folder) / f"Take 2026-10-27 {h}.csv" for h in hours] for folder, hours in RUNS.items()}


def analyse(rels, quiet=True):
    """frequency_analysis.draw on these takes; returns its summary numbers (fa._last['s'])."""
    with contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext():
        fa.draw(Figure(), fa.ROOT, rels, status=lambda s: None)
    return fa._last["s"]


def limits_per_input():
    rows = {folder: analyse(rels) for folder, rels in TAKES.items()}
    lo, hi = [s["f999"] for s in rows.values()], [s["f_snr"] for s in rows.values()]
    return min(lo), max(lo), min(hi), max(hi)


if __name__ == "__main__":
    # 1. all 15 runs, pendulum position: Fig. 16
    all_runs = [r for rels in TAKES.values() for r in rels]
    s = analyse(all_runs, quiet=False)
    out = fa.export(paths.FIGURES / "psd_cutoff")
    print(f"15 runs: 99 % of the power below {s['f99']:.1f} Hz, 99.9 % below {s['f999']:.1f} Hz (lower limit); "
          f"PSD above 10x the noise floor up to {s['f_snr']:.1f} Hz (upper limit). Saved {out}")

    # 2. each input on its own
    print("per input, position: lower %.1f-%.1f Hz, upper %.1f-%.1f Hz" % limits_per_input())

    # 3. the up-down test of 9 Oct (the highest frequencies of all tests), pendulum position
    updown = [Path("09_10/Up_Down/minus1_1_2sec") / f"Take 2026-10-09 {h}.csv"
              for h in ("10.39.32 AM", "10.40.34 AM", "10.41.36 AM", "10.42.56 AM", "10.43.55 AM")]
    s = analyse(updown)
    print(f"up-down test (5 runs): 99.9 % below {s['f999']:.1f} Hz, upper limit {s['f_snr']:.1f} Hz")

    # 4. each input on its own, joint angle phi
    fa.SIGNAL, fa.BODY, fa.RELATIVE_TO, fa.AXIS = "angle", "Pendulum", "InnerRing", "Y"
    fa._cache.clear()
    print("per input, angle phi: lower %.1f-%.1f Hz, upper %.1f-%.1f Hz" % limits_per_input())

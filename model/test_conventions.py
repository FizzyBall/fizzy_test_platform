"""
Check that the two angle conventions give the same motion: simulation.ipynb (original coordinates q1, q2, q3) and
simulation_ypr.ipynb (yaw-pitch-roll psi, theta, phi of the paper).

Conversion between the two: the ypr frames are the original frames with the axes relabelled (ring frames:
x_ypr = -y_orig, y_ypr = x_orig; pendulum assembly: base orientation turned 180 deg about the vertical), so the
angles convert one to one: psi = q1, theta = q2, phi = q3, and u1, u2 are the same.

Run both notebooks first (reproduce_all.py does this). The test compares, for all 15 runs, the simulated-vs-measured
metrics both notebooks write (correlation, amplitude ratio and RMSE of yaw and pitch over the open-loop window and
the 2 s re-initialised segments). The measured angles are the same data in both, so any difference comes from the
simulated psi(t), theta(t) of the two models.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "processing"))
import paths  # noqa: E402

TOL = {"corr": 1e-3, "amp": 1e-3, "RMSE": 1e-3, "std meas": 1e-9}   # [-], [-], [deg], [deg]


def load(folder):
    df = pd.read_csv(folder / "figA_correlations.csv")
    return df.set_index(["movement", "session", "take"]).sort_index()


ypr = load(paths.FIGURES)
orig = load(paths.FIGURES / "original_coordinates")
assert list(ypr.index) == list(orig.index), "the two notebooks did not use the same runs"

worst, failed = {}, []
for col in ypr.columns:
    kind = next(k for k in TOL if k in col)
    d = float(np.max(np.abs(ypr[col].to_numpy(float) - orig[col].to_numpy(float))))
    worst[col] = d
    if d > TOL[kind]:
        failed.append(f"{col}: max |difference| {d:.2e} > {TOL[kind]:.0e}")

print(f"{len(ypr)} runs compared, theta = q2 and psi = q1 (one-to-one conversion)")
for col, d in worst.items():
    print(f"  {col:20s} max |ypr - original| = {d:.2e}")
if failed:
    print("FAILED:\n  " + "\n  ".join(failed))
    sys.exit(1)
print("OK: both conventions give the same motion (within the solver tolerance)")

"""
Rest noise vs motion, for pitch theta (q2, inner ring) and yaw psi (q1, outer ring).
For every 27 Oct small-input run that passes take_check:
    - std of the angle in the still 5 s baseline (rest / measurement noise)
    - std of the angle over T_MOTION s from the start of actuation (the "std meas." of Table II)
For the balanced single-swing runs also the sim-vs-measurement RMSE per run, read from the existing
Table II output (RMSE_CSV, made by PaperFigures.ipynb), next to the baseline std and their ratio.

Same signal as in the simulation comparison: mocap_to_q.load_q with the fixed session hinge axes,
the IMU zero offsets and the CUTOFF_MEAS low-pass filter. take_check below is a copy of the one in
V16_RodHolders.ipynb (paper figures settings cell), unchanged, except that it also returns kin.
One row per run is saved to OUT_CSV.

Press Run.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from mocap_to_q import load_q, with_signs
from imu_offsets import imu_offsets
from hinge_axes import load_axes
import paths


# =============================================================================
# SETTINGS
# =============================================================================
HERE        = Path(__file__).resolve().parent
OPT_ROOT    = paths.OPTITRACK
CUTOFF_MEAS = 10.0     # [Hz] low-pass of the measured angles (same as V16_RodHolders.ipynb)
T_MOTION    = 8.0      # [s] window from the start of actuation for the motion std (= T_PLOT in V16)
OUT_CSV     = paths.FIGURES / "baseline_noise.csv"
RMSE_CSV    = paths.FIGURES / "figA_correlations.csv"   # Table II, read only

# Angles to analyse: state in load_q -> name in the printout and in RMSE_CSV
ANGLES = {"q2": "pitch", "q1": "yaw"}

# take_check limits (same values as V16_RodHolders.ipynb)
Q2_REST_EXPECTED = {"balanced": (0.0, 2.0), "unbalanced": (+3.0, 1.0)}   # [deg] centre, tolerance
Q3_REST_MAX = 2.0      # [deg]
STILL_MAX   = 0.5      # [deg] max std of q2, q3 in the baseline
SYNC_MIN    = 0.95
T_MIN_AFTER = 4.0      # [s]

SESSION_SIGNS = {"balanced": {"q2": -1, "q3": +1}, "unbalanced": {"q2": -1, "q3": +1}}

# 27 Oct small-input runs: (movement, session, folder). Only the takes directly in the folder
# (sub-folders such as "swinging" are not included). "swing" = swing150 + rotate180, as in Table II.
FOLDERS = [
    ("swing",     "balanced",   "27_10/balanced/swing150"),
    ("swing",     "balanced",   "27_10/balanced/rotate180"),
    ("sinusoid",  "balanced",   "27_10/balanced/smallsine_slow"),
    ("sinusoid",  "balanced",   "27_10/balanced/smallsine_fn"),
    ("staircase", "balanced",   "27_10/balanced/staircase/staircase_pos"),
    ("staircase", "balanced",   "27_10/balanced/staircase/staircase_neg"),
    ("swing",     "unbalanced", "27_10/unbalanced/swing150"),
    ("sinusoid",  "unbalanced", "27_10/unbalanced/small_sine_slow"),
    ("sinusoid",  "unbalanced", "27_10/unbalanced/small_sine_fn"),
    ("staircase", "unbalanced", "27_10/unbalanced/staircase/Staircase_pos"),
    ("staircase", "unbalanced", "27_10/unbalanced/staircase/Staircase_neg"),
]
# =============================================================================


def axes_for(session):
    return load_axes("27_10", session)


def take_check(path, session):
    """Copy of take_check in V16_RodHolders.ipynb. Also returns the filtered angles (kin)."""
    hinges_i = with_signs(SESSION_SIGNS[session])
    axes_i = axes_for(session)
    try:
        offs, info = imu_offsets(path, hinges=hinges_i, return_info=True, verbose=False, axes=axes_i)
    except (FileNotFoundError, RuntimeError) as err:
        return False, f"no IMU zero ({err})", None, None
    reasons = []
    if info["sync_match"] < SYNC_MIN:
        reasons.append(f"IMU sync match {info['sync_match']:.2f}")
    kin_c = load_q(path, hinges=hinges_i, zero_offsets=offs, cutoff_hz=CUTOFF_MEAS, axes=axes_i)
    tb0, tb1 = info["baseline"]
    base = kin_c[(kin_c["time"] >= tb0) & (kin_c["time"] <= tb1)]
    q2_rest, q3_rest = np.rad2deg(base["q2"].mean()), np.rad2deg(base["q3"].mean())
    still = np.rad2deg(base[["q2", "q3"]].std()).max()
    if still > STILL_MAX:
        reasons.append(f"not still in the baseline (std {still:.1f} deg)")
    if abs(q3_rest) > Q3_REST_MAX:
        reasons.append(f"q3 at rest {q3_rest:+.1f} deg")
    if session in Q2_REST_EXPECTED:
        c0, tol = Q2_REST_EXPECTED[session]
        if abs(q2_rest - c0) > tol:
            reasons.append(f"q2 at rest {q2_rest:+.1f} deg")
    t_after = kin_c["time"].iloc[-1] - info["t_actuation"]
    if t_after < T_MIN_AFTER:
        reasons.append(f"only {t_after:.1f} s recorded after the onset")
    return not reasons, "; ".join(reasons), kin_c, info


def baseline_std(kin, info, q):
    """std of angle q [deg] in the IMU baseline window (same samples as take_check)."""
    tb0, tb1 = info["baseline"]
    base = kin[(kin["time"] >= tb0) & (kin["time"] <= tb1)]
    return np.rad2deg(base[q].std())


def motion_std(kin, t_a, q):
    """std of angle q [deg] over T_MOTION s from t_a (population std, as in Table II)."""
    t_b = min(t_a + T_MOTION, kin["time"].iloc[-1])
    w = (kin["time"] >= t_a) & (kin["time"] <= t_b)
    return np.rad2deg(kin[q][w].std(ddof=0))


def summary(label, values):
    v = np.array(values)
    if len(v) == 0:
        print(f"  {label:32s} no runs")
        return
    print(f"  {label:32s} n = {len(v):2d}   median {np.median(v):.3f} deg   range {v.min():.3f} - {v.max():.3f} deg")


# --- every run: take_check, then the std of each angle ---------------------------------------------
rows = []
print(f"{'movement':10s} {'session':10s} {'take':12s}"
      + "".join(f" {n + ' base':>10s} {n + ' 8 s':>9s}" for n in ANGLES.values()) + "  check")
for movement, session, folder in FOLDERS:
    for path in sorted((OPT_ROOT / folder).glob("Take*.csv")):
        ok, reason, kin, info = take_check(path, session)
        row = dict(movement=movement, session=session, folder=folder, take=path.stem[16:],
                   passed_take_check=ok, fail_reason=reason)
        for q in ANGLES:
            row[f"{q}_baseline_std_deg"] = baseline_std(kin, info, q) if kin is not None else np.nan
            row[f"{q}_std_{T_MOTION:.0f}s_from_actuation_deg"] = motion_std(kin, info["t_actuation"], q) if ok else np.nan
        rows.append(row)
        print(f"{movement:10s} {session:10s} {row['take']:12s}"
              + "".join(f" {row[f'{q}_baseline_std_deg']:10.3f} {row[f'{q}_std_{T_MOTION:.0f}s_from_actuation_deg']:9.3f}"
                        for q in ANGLES)
              + f"  {'ok' if ok else 'FAIL: ' + reason}")

df = pd.DataFrame(rows)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV, index=False, float_format="%.4f")
print(f"\nSaved {OUT_CSV}")


# --- summaries per group --------------------------------------------------------------------------
passed = df[df["passed_take_check"]]
groups = {"a) all balanced runs":          passed[passed["session"] == "balanced"],
          "b) balanced single-swing runs": passed[(passed["session"] == "balanced") & (passed["movement"] == "swing")],
          "c) all unbalanced runs":        passed[passed["session"] == "unbalanced"]}

for q, name in ANGLES.items():
    print(f"\n=== {name} ({q}), {CUTOFF_MEAS:.0f} Hz low-pass, runs that pass take_check ===")
    print("Baseline std (rest, 5 s):")
    for label, g in groups.items():
        summary(label, g[f"{q}_baseline_std_deg"])
    print(f"Std over {T_MOTION:.0f} s from the start of actuation (motion):")
    for label, g in groups.items():
        summary(label, g[f"{q}_std_{T_MOTION:.0f}s_from_actuation_deg"])


# --- balanced single swing: sim-vs-measurement RMSE (from Table II) vs rest noise ------------------
table2 = pd.read_csv(RMSE_CSV)
table2 = table2[(table2["movement"] == "swing") & (table2["session"] == "balanced")].set_index("take")
bal_swing = groups["b) balanced single-swing runs"]
for q, name in ANGLES.items():
    print(f"\n=== Balanced single swing, {name}: RMSE sim vs measurement (from {RMSE_CSV.name}) vs rest noise ===")
    print(f"  {'take':12s} {'RMSE':>8s} {'base std':>9s} {'RMSE/base':>10s} {'8 s std':>8s}")
    rmse_all = []
    for _, r in bal_swing.iterrows():
        rmse = table2.loc[r["take"], f"{name} RMSE"] if r["take"] in table2.index else np.nan
        base = r[f"{q}_baseline_std_deg"]
        rmse_all.append(rmse)
        print(f"  {r['take']:12s} {rmse:8.3f} {base:9.4f} {rmse / base:10.1f} "
              f"{r[f'{q}_std_{T_MOTION:.0f}s_from_actuation_deg']:8.3f}")
    summary("RMSE", rmse_all)

"""
Compare the IMU with OptiTrack for EVERY recording at once, and save one table (for the thesis results).

Press Run. It:
1. pairs every IMU log with the OptiTrack take whose end time is closest (within MAX_GAP s),
2. runs the same sync + mount fit as compare_imu.py (settings are taken from there),
3. measures the agreement OUTSIDE the fitting window, while the pendulum moves:
   per-axis correlation and RMSE of the angular velocity,
4. saves everything in imu_validation_results.csv and prints a summary.

A pair with a low correlation (< MIN_CORR) is almost always NOT the same recording
(e.g. the IMU logged while OptiTrack wasn't), so it is listed but left out of the summary.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import compare_imu as c
import paths


# =============================================================================
# SETTINGS
# =============================================================================
MAX_GAP  = 30            # s; IMU log and take must end within this of each other to count as a pair
MIN_CORR = 0.9           # mean per-axis correlation below this -> "not the same recording", left out of the summary
# FILTER   = "09_10 Constant_Effort"   # only takes whose folder/file name contains all these words ("" -> all takes)
FILTER   = "09_10"   # only takes whose folder/file name contains all these words ("" -> all takes)
MAX_RUNS = None             # at most this many pairs (None -> all of them)
OUT_CSV  = paths.FIGURES / "imu_validation_results.csv"
# =============================================================================


def make_pairs(take_root, imu_files):
    """[(take path, imu path, seconds between their end times)], at most one IMU log per take."""
    takes = {}
    for rel in c.ptp.find_takes(take_root):
        if not c.ptp.matches(rel, FILTER.lower().split()):
            continue
        try:
            takes[take_root / rel] = c.take_end_time(take_root / rel)
        except Exception as e:
            print(f"{rel.name}: no start time ({e})")
    best = {}                                            # take -> (imu, dt), keep the closest IMU log
    for imu, t_imu in imu_files.items():
        take, t_end = min(takes.items(), key=lambda kv: abs((t_imu - kv[1]).total_seconds()))
        dt = (t_imu - t_end).total_seconds()
        if abs(dt) <= MAX_GAP and (take not in best or abs(dt) < abs(best[take][1])):
            best[take] = (imu, dt)
    return sorted((take, imu, dt) for take, (imu, dt) in best.items())


def main():
    imu_files = c.find_imu_files(c.IMU_ROOT)
    pairs = make_pairs(c.TAKE_ROOT, imu_files)
    print(f"{len(imu_files)} IMU logs, {len(pairs)} paired with a take (end times within {MAX_GAP} s)")
    if MAX_RUNS is not None:
        pairs = pairs[:MAX_RUNS]
    print(f"Comparing {len(pairs)} of them\n")

    rows = []
    for n, (take, imu, dt) in enumerate(pairs, 1):
        print(f"--- {n}/{len(pairs)}: {take.name}  +  {imu.name}")
        row = dict(take=take.relative_to(c.TAKE_ROOT).as_posix(), imu=imu.name, test=imu.parent.name,
                   end_time_diff_s=round(dt, 1))
        try:
            d = c.analyse(c.load_take(take)[1], imu, "Pendulum", "Frame")
            if "imu_error" in d:
                raise RuntimeError(d["imu_error"])
            i = d["imu"]
            row.update(offset_s=i["offset"], sync_corr=i["sync_corr"], mount_fit_rms_dps=i["rms"],
                       mount_x_deg=i["mount_euler"][0], mount_y_deg=i["mount_euler"][1],
                       mount_z_deg=i["mount_euler"][2],
                       corr_x=i["corr"][0], corr_y=i["corr"][1], corr_z=i["corr"][2], corr_mean=i["match"],
                       rmse_x_dps=i["rmse"][0], rmse_y_dps=i["rmse"][1], rmse_z_dps=i["rmse"][2],
                       speed_rms_dps=i["speed_rms"], n_samples=i["n_test"])
            row["same_recording"] = bool(i["match"] >= MIN_CORR)
        except Exception as e:
            print(f"    failed: {e}")
            row.update(error=str(e), same_recording=False)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, float_format="%.4f")
    print(f"\nSaved {OUT_CSV}")

    # --- summary ---------------------------------------------------------------
    ok = df[df["same_recording"]]
    print(f"\n{len(ok)} of {len(df)} pairs are the same recording (mean correlation >= {MIN_CORR}); "
          f"{(~df['same_recording']).sum()} left out:")
    for _, r in df[~df["same_recording"]].iterrows():
        why = r["error"] if isinstance(r.get("error"), str) else f"correlation {r['corr_mean']:.2f}"
        print(f"    {r['imu']}: {why}")
    if ok.empty:
        return
    cols = ["sync_corr", "offset_s", "mount_fit_rms_dps", "corr_x", "corr_y", "corr_z", "corr_mean",
            "rmse_x_dps", "rmse_y_dps", "rmse_z_dps", "speed_rms_dps", "mount_x_deg", "mount_y_deg", "mount_z_deg"]
    print("\nOver all valid runs:")
    print(ok[cols].agg(["mean", "std", "min", "max"]).T.round(3).to_string())
    print("\nPer test type (mean):")
    print(ok.groupby("test")[["corr_mean", "rmse_x_dps", "rmse_y_dps", "rmse_z_dps"]]
          .agg(["count", "mean"]).round(3).to_string())


if __name__ == "__main__":
    main()

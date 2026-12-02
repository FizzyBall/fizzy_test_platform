"""
Numbers for the results section: repeatability of the large inputs (9 Oct, 5 runs per test) and the
small inputs (27 Oct, 3 runs per test, balanced and unbalanced).

Angles (ZYX order, as in the thesis), each measured between two rigid bodies about the joint's own axis:
    psi   = yaw   = OuterRing in Frame       (q1)
    theta = pitch = InnerRing in OuterRing   (q2)
    phi   = roll  = Pendulum in InnerRing    (q3)  - what the motor drives on 27 Oct
The psi and theta axes are fitted once, on the large sinusoid, and used for every test (as in
plot_sine_compare.py). The phi axis is fitted per session (the Pendulum rigid body differs between sessions).

Preprocessing, the same for every run:
    1. look for the onset only after the handling at the start of the recording:
       9 Oct: after CUT_START s; 27 Oct: from COMMAND_LEAD s before the command starts (the IMU log
       gives the command, synced to OptiTrack as in compare_imu.py);
    2. t = 0 at the onset of motion: the first sample where |angle - angle at start| > ONSET_THRESHOLD
       (angle = theta, except for the push test where theta hardly moves: there phi is used);
    3. every angle is set to 0 at its rest level: the mean over REST_WINDOW (just before the onset);
    4. angles are unwrapped, so full revolutions keep counting.
For the comparisons between runs, all runs are interpolated onto one common time grid (FS Hz).

Change the SETTINGS and press Run. Writes CSV files and summary_tables.tex into OUT_DIR, and prints
LaTeX tables plus a check of the numbers already used in the thesis text.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from scipy.signal import correlate, correlation_lags
from optitrack_io import load_take
import paths
import compare_imu as c             # only for the IMU sync (staircase: when does each step start?)


# =============================================================================
# SETTINGS
# =============================================================================
ROOT     = paths.OPTITRACK
IMU_ROOT = paths.IMU
OUT_DIR  = paths.FIGURES / "results_repeatability"

# Preprocessing
CUT_START       = 10            # s; 9 Oct: look for the onset only after this time in the recording
COMMAND_LEAD    = 1.0           # s; 27 Oct: look for the onset from this long before the command starts
                                #    (command start from the IMU log, synced as in compare_imu.py)
ONSET_THRESHOLD = 2.0           # deg; t = 0 where the onset angle first moves more than this
REST_WINDOW     = (-0.5, -0.1)  # s; rest level = mean over this window before the onset
FS              = 120           # Hz; common time grid for the comparisons between runs (= OptiTrack rate)
AXIS_FOLDER     = "09_10/Sinusoid/A_1_f1_30cycles"   # psi and theta axes are fitted on this test
# phi (pendulum) axis per session: the Pendulum rigid body differs between the two sessions
PHI_AXIS_FOLDER = {"09_10": "09_10/Sinusoid/A_1_f1_30cycles",
                   "27_10": "27_10/balanced/staircase/staircase_pos"}

# Large inputs
DIVERGENCE_THRESHOLD = 20.0     # deg; runs have "diverged" when their spread in theta goes above this
PASS_ANGLES          = (90, 180)  # deg; time at which |theta| first passes these
TRAVEL_WINDOW        = 30.0     # s; total angle travelled and net rotation over the first this many s

# Small inputs
PHASE_WINDOW    = 5.0           # s; phase lag in the first and the last this many s of the sinusoid
SINE_FREQ       = 0.4           # Hz; to turn a time lag into a phase lag
STEADY_WINDOW   = 1.0           # s; steady-state value = mean over the last this many s of each step
PUSH_TARGET     = 120.0         # deg; "reached" when |peak| >= this
SETTLE_BAND     = 2.0           # deg; settled when the angle stays within this of its final value
FINAL_WINDOW    = 1.0           # s; final value = mean over the last this many s of the window
IMU_MAX_GAP     = 30            # s; an IMU log belongs to a take if their end times are this close

# Tests. window = (start, end) in s after the onset, used for every metric of that test.
LARGE = "large"
TESTS = [
    dict(name="ce_pos",    kind=LARGE, config="-", window=(0, 30), folder="09_10/Constant_Effort/A_1_30s",
         title="Constant effort $u=+1$"),
    dict(name="ce_neg",    kind=LARGE, config="-", window=(0, 30), folder="09_10/Constant_Effort/A_minus1_30s",
         title="Constant effort $u=-1$"),
    dict(name="sine_large", kind=LARGE, config="-", window=(0, 30), folder="09_10/Sinusoid/A_1_f1_30cycles",
         title="Sinusoid $A=1$, $f=1$ Hz"),
    dict(name="up_down",   kind=LARGE, config="-", window=(0, 30), folder="09_10/Up_Down/minus1_1_2sec",
         title="Up-down $u=+1\\to-1$, 2 s hold, no gap"),

    dict(name="sine_small", kind="sine", config="balanced",   window=(0, 12.5), folder="27_10/balanced/smallsine_slow",
         title="Sinusoid $A=0.5$, $f=0.4$ Hz"),
    dict(name="sine_small", kind="sine", config="unbalanced", window=(0, 12.5), folder="27_10/unbalanced/small_sine_slow",
         title="Sinusoid $A=0.5$, $f=0.4$ Hz"),
    dict(name="staircase_pos", kind="staircase", config="balanced",   window=(0, 20), folder="27_10/balanced/staircase/staircase_pos",
         title="Staircase $u=+0.2\\ldots+0.6$"),
    dict(name="staircase_pos", kind="staircase", config="unbalanced", window=(0, 20), folder="27_10/unbalanced/staircase/Staircase_pos",
         title="Staircase $u=+0.2\\ldots+0.6$"),
    dict(name="staircase_neg", kind="staircase", config="balanced",   window=(0, 20), folder="27_10/balanced/staircase/staircase_neg",
         title="Staircase $u=-0.2\\ldots-0.6$"),
    dict(name="staircase_neg", kind="staircase", config="unbalanced", window=(0, 20), folder="27_10/unbalanced/staircase/Staircase_neg",
         title="Staircase $u=-0.2\\ldots-0.6$"),
    dict(name="push_pos",  kind="push", config="balanced", window=(0, 15), folder="27_10/balanced/push90/Push90_plus",
         title="Push $u=+0.5$, 0.3 s"),
    dict(name="push_neg",  kind="push", config="balanced", window=(0, 15), folder="27_10/balanced/push90/Push90_minus",
         title="Push $u=-0.5$, 0.3 s"),
    # No unbalanced push was recorded on 27 Oct.
]
# The angle used for the onset. theta everywhere, except the push: theta stays below 1 deg there.
ONSET_ANGLE = {"push": "phi"}
# =============================================================================

JOINTS = {  # angle: (parent, child, reference direction for the sign of the fitted axis, in parent axes)
    "psi":   ("Frame",     "OuterRing", [0, 1, 0]),
    "theta": ("OuterRing", "InnerRing", [0, 0, 1]),
    "phi":   ("InnerRing", "Pendulum",  None),   # None: largest component of the axis positive (sign not checked)
}


# --- angles --------------------------------------------------------------------------------------------
def rotation(rb, body):
    return R.from_quat(rb[[f"{body}_qx", f"{body}_qy", f"{body}_qz", f"{body}_qw"]].to_numpy())


def joint_rotation(rb, angle):
    """Child in the parent frame, relative to the first frame."""
    parent, child, _ = JOINTS[angle]
    rel = rotation(rb, parent).inv() * rotation(rb, child)
    return rel * rel[0].inv()


def fit_axis(rotations, angle):
    """Hinge axis = main direction of all rotation vectors (all runs together)."""
    rv = np.vstack([r.as_rotvec() for r in rotations])
    axis = np.linalg.eigh(rv.T @ rv)[1][:, -1]
    ref = JOINTS[angle][2]
    if ref is None:
        ref = np.sign(axis[np.argmax(np.abs(axis))]) * np.eye(3)[np.argmax(np.abs(axis))]
    return axis if axis @ ref >= 0 else -axis


def angle_about(rot, axis):
    """Signed angle [deg] about a fixed axis, unwrapped."""
    q = rot.as_quat()
    return np.degrees(np.unwrap(2 * np.arctan2(q[:, :3] @ axis, q[:, 3])))


LOADED = {}


def load_rbs(folder):
    """[(path, rigid-body data)] for every take in the folder (sub-folders such as "swinging" not included)."""
    if folder not in LOADED:
        LOADED[folder] = [(p, load_take(p)[1]) for p in sorted((ROOT / folder).glob("Take*.csv"))]
    return LOADED[folder]


def after(rb, t_start):
    return rb[rb["time"] >= t_start].reset_index(drop=True)


def make_run(path, rb_full, axes, onset_angle, t_start):
    """One run: t (0 at onset) and psi, theta, phi [deg], each 0 at rest before the onset.
    The onset is searched from t_start [s in the recording] on."""
    rb = after(rb_full, t_start)
    t_rec = rb["time"].to_numpy()
    ang = {a: angle_about(joint_rotation(rb, a), axes[a]) for a in JOINTS}
    moved = np.abs(ang[onset_angle] - ang[onset_angle][0]) > ONSET_THRESHOLD
    if not moved.any():
        print(f"  {path.name}: {onset_angle} never moves more than {ONSET_THRESHOLD} deg -> run skipped")
        return None
    i0 = int(np.argmax(moved))
    t = t_rec - t_rec[i0]
    rest = (t >= REST_WINDOW[0]) & (t <= REST_WINDOW[1])
    if not rest.any():
        rest = slice(0, 1)
    run = dict(name=path.stem.replace("Take ", ""), path=path, t=t, onset_rec=t_rec[i0])
    for a in JOINTS:
        run[a] = ang[a] - np.mean(ang[a][rest])
    return run


# --- small helpers ---------------------------------------------------------------------------------------
def on_grid(runs, window):
    """Common time grid inside the window (cut to the shortest run) and one array (runs x samples) per angle."""
    end = min(window[1], min(r["t"][-1] for r in runs))
    grid = np.arange(window[0], end, 1 / FS)
    return grid, {a: np.array([np.interp(grid, r["t"], r[a]) for r in runs]) for a in JOINTS}


def pearson(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def first_time(t, mask):
    return float(t[np.argmax(mask)]) if mask.any() else np.nan


def window_mask(t, a, b):
    return (t >= a) & (t <= b)


def lag_seconds(a, b, max_lag):
    """Time lag of b behind a [s] from the peak of the cross-correlation (|lag| <= max_lag)."""
    xc = correlate(b - b.mean(), a - a.mean(), mode="full")
    lags = correlation_lags(len(b), len(a), mode="full") / FS
    ok = np.abs(lags) <= max_lag
    return float(lags[ok][np.argmax(xc[ok])])


# --- IMU: the command u on the OptiTrack clock (27 Oct tests) --------------------------------------------
IMU_FILES = None


def command_steps(path, rb_full):
    """Steps of the command as a list of (t_start, t_end, u), t in s on the OptiTrack recording clock.
    The IMU log of this take is found by its end time; the clocks are synced as in compare_imu.py."""
    global IMU_FILES
    if IMU_FILES is None:
        IMU_FILES = c.find_imu_files(IMU_ROOT)
    cand = c.imu_candidates(path, IMU_FILES, n=1)
    if not cand or abs(cand[0][1]) > IMU_MAX_GAP:
        print(f"  {path.name}: no IMU log within {IMU_MAX_GAP} s -> no command times")
        return None
    imu_path = cand[0][0]
    log = pd.read_csv(imu_path, comment="#")
    t_imu, _, gyro = c.load_imu(imu_path)
    t_opt = rb_full["time"].to_numpy()
    offset, _, match = c.find_offset(t_opt, c.body_rate(rotation(rb_full, "Pendulum"), t_opt), t_imu, gyro)
    print(f"    {path.name} <- IMU log {imu_path.name}, sync match {match:.2f}")
    log["t_rec"] = log["t_s"] + offset
    act = log[log["phase"] == "actuation"]
    dt = np.median(np.diff(log["t_s"]))
    return [(g["t_rec"].iloc[0], g["t_rec"].iloc[-1] + dt, g["command"].median())
            for _, g in act.groupby("segment")]


# --- metrics ----------------------------------------------------------------------------------------------
def shared_metrics(runs, grid, A, test):
    """Per run: max |psi|. Per pair: Pearson r of theta and psi. Group: spread (std over runs) mean / max."""
    rows = [dict(run=r["name"], onset_rec_s=r["onset_rec"], max_abs_psi=np.abs(A["psi"][k]).max())
            for k, r in enumerate(runs)]
    pairs = [dict(pair=f"{i+1}-{j+1}", r_theta=pearson(A["theta"][i], A["theta"][j]),
                  r_psi=pearson(A["psi"][i], A["psi"][j]))
             for i, j in combinations(range(len(runs)), 2)]
    group = {}
    for a in ("theta", "psi"):
        s = A[a].std(axis=0, ddof=1)
        group[f"spread_{a}_mean"], group[f"spread_{a}_max"] = s.mean(), s.max()
    group["max_abs_psi_mean"] = np.mean([r["max_abs_psi"] for r in rows])
    return rows, pairs, group


def large_metrics(runs, grid, A, rows, pairs, group):
    th = A["theta"]
    for k, r in enumerate(runs):
        for p in PASS_ANGLES:
            rows[k][f"t_pass_{p}"] = first_time(r["t"], (r["t"] >= 0) & (np.abs(r["theta"]) >= p))
        m = window_mask(r["t"], 0, TRAVEL_WINDOW)
        rows[k]["travelled_rev"] = np.sum(np.abs(np.diff(r["theta"][m]))) / 360
        rows[k]["net_rev"] = (r["theta"][m][-1] - r["theta"][m][0]) / 360
        rows[k]["direction"] = int(np.sign(rows[k]["net_rev"]))
    # divergence: per pair |theta_i - theta_j| > threshold; overall: std over all runs > threshold
    for p, (i, j) in zip(pairs, combinations(range(len(runs)), 2)):
        t_div = first_time(grid, np.abs(th[i] - th[j]) > DIVERGENCE_THRESHOLD)
        p["t_div"] = t_div
        before = grid < t_div if np.isfinite(t_div) else np.ones_like(grid, bool)
        for a in ("theta", "psi"):
            p[f"r_{a}_before"] = pearson(A[a][i][before], A[a][j][before])
            p[f"r_{a}_after"] = pearson(A[a][i][~before], A[a][j][~before])
    group["t_div_overall"] = first_time(grid, th.std(axis=0, ddof=1) > DIVERGENCE_THRESHOLD)
    d = [r["direction"] for r in rows]
    group["n_positive"], group["n_negative"] = d.count(1), d.count(-1)


def sine_metrics(runs, grid, A, rows, pairs, group, window):
    for k in range(len(runs)):
        rows[k]["max_theta"] = A["theta"][k].max()
    first = grid <= window[0] + PHASE_WINDOW
    last = grid >= grid[-1] - PHASE_WINDOW
    max_lag = 0.5 / SINE_FREQ                   # half a period: no cycle slips
    for p, (i, j) in zip(pairs, combinations(range(len(runs)), 2)):
        p["lag_first_s"] = lag_seconds(A["theta"][i][first], A["theta"][j][first], max_lag)
        p["lag_last_s"] = lag_seconds(A["theta"][i][last], A["theta"][j][last], max_lag)
        p["drift_s"] = p["lag_last_s"] - p["lag_first_s"]
        p["drift_deg"] = p["drift_s"] * SINE_FREQ * 360


def staircase_metrics(runs, rows):
    for k, r in enumerate(runs):
        if r["steps"] is None:
            continue
        steps = [(a - r["onset_rec"], b - r["onset_rec"], u) for a, b, u in r["steps"]]   # 0 = onset
        u_at = lambda t: next((u for a, b, u in steps if a <= t < b), 0.0)
        rows[k]["deadband_u_theta"] = abs(u_at(0.0))         # theta onset is t = 0
        # phi: same threshold, measured from its value when the command starts
        # (phi is zeroed at the theta onset, by then the pendulum has already turned)
        t0 = steps[0][0]
        phi0 = np.interp(t0, r["t"], r["phi"])
        phi_on = first_time(r["t"], (r["t"] >= t0) & (np.abs(r["phi"] - phi0) > ONSET_THRESHOLD))
        rows[k]["deadband_u_phi"] = abs(u_at(phi_on))
        for n, (a, b, u) in enumerate(steps, 1):
            m = window_mask(r["t"], b - STEADY_WINDOW, b)
            key = f"s{n}_u{u:+.1f}"
            rows[k][f"theta_ss_{key}"] = r["theta"][m].mean() if m.any() else np.nan
            rows[k][f"theta_p2p_{key}"] = np.ptp(r["theta"][m]) if m.any() else np.nan


def push_metrics(runs, rows, window):
    """Peak = largest |angle| (signed), final = mean over the last FINAL_WINDOW s of the window,
    overshoot = |peak| - |final|, settling = last time the angle is more than SETTLE_BAND from final."""
    for k, r in enumerate(runs):
        m = window_mask(r["t"], *window)
        t = r["t"][m]
        for a in ("theta", "phi"):
            x = r[a][m]
            final = x[t >= t[-1] - FINAL_WINDOW].mean()
            peak = x[np.argmax(np.abs(x))]
            outside = np.abs(x - final) > SETTLE_BAND
            rows[k][f"{a}_peak"] = peak
            rows[k][f"{a}_t_peak"] = float(t[np.argmax(np.abs(x))])
            rows[k][f"{a}_final"] = final
            rows[k][f"{a}_overshoot_deg"] = abs(peak) - abs(final)
            rows[k][f"{a}_overshoot_pct"] = 100 * (abs(peak) - abs(final)) / abs(final) if abs(final) > SETTLE_BAND else np.nan
            rows[k][f"{a}_settling_s"] = float(t[np.where(outside)[0][-1]]) if outside.any() else 0.0
            rows[k][f"{a}_reached_{PUSH_TARGET:.0f}"] = bool(abs(peak) >= PUSH_TARGET)


# --- run everything ---------------------------------------------------------------------------------------
OUT_DIR.mkdir(exist_ok=True)

def fit_on(folder, angle):
    return fit_axis([joint_rotation(after(rb, CUT_START), angle) for _, rb in load_rbs(folder)], angle)


print(f"Fitting the joint axes (psi, theta on {AXIS_FOLDER}; phi per session)")
shared = {a: fit_on(AXIS_FOLDER, a) for a in ("psi", "theta")}
AXES = {s: dict(shared, phi=fit_on(f, "phi")) for s, f in PHI_AXIS_FOLDER.items()}
for s, axes in AXES.items():
    for a, v in axes.items():
        print(f"  {s} {a:5s} axis (in {JOINTS[a][0]} axes): [{v[0]:+.3f} {v[1]:+.3f} {v[2]:+.3f}]")

results = []        # one dict per (test, config): test settings + runs, pairs, group, per-run raw data
for test in TESTS:
    print(f"\n=== {test['name']} ({test['config']}): {test['folder']}")
    session = test["folder"].split("/")[0]
    onset_angle = ONSET_ANGLE.get(test["kind"], "theta")
    runs = []
    for path, rb_full in load_rbs(test["folder"]):
        steps, t_start = None, CUT_START
        if test["kind"] != LARGE:                       # 27 Oct: start looking just before the command
            steps = command_steps(path, rb_full)
            if steps is not None:
                t_start = steps[0][0] - COMMAND_LEAD
        run = make_run(path, rb_full, AXES[session], onset_angle, t_start)
        if run is not None:
            run["steps"] = steps
            runs.append(run)
    if len(runs) < 2:
        print("  fewer than 2 runs -> skipped")
        continue
    grid, A = on_grid(runs, test["window"])
    rows, pairs, group = shared_metrics(runs, grid, A, test)
    for row, r in zip(rows, runs):                      # delay between command start and onset of motion
        row["onset_after_command_s"] = r["onset_rec"] - r["steps"][0][0] if r["steps"] else np.nan
    if test["kind"] == LARGE:
        large_metrics(runs, grid, A, rows, pairs, group)
    elif test["kind"] == "sine":
        sine_metrics(runs, grid, A, rows, pairs, group, test["window"])
    elif test["kind"] == "staircase":
        staircase_metrics(runs, rows)
    elif test["kind"] == "push":
        push_metrics(runs, rows, test["window"])
    group.update(n_runs=len(runs), window_end_s=grid[-1])
    results.append(dict(test=test, runs=runs, rows=rows, pairs=pairs, group=group, grid=grid, A=A))


# --- CSV files --------------------------------------------------------------------------------------------
for name in dict.fromkeys(r["test"]["name"] for r in results):
    res = [r for r in results if r["test"]["name"] == name]
    pd.DataFrame([dict(config=r["test"]["config"], **row) for r in res for row in r["rows"]]) \
        .to_csv(OUT_DIR / f"runs_{name}.csv", index=False, float_format="%.4g")
    pd.DataFrame([dict(config=r["test"]["config"], **p) for r in res for p in r["pairs"]]) \
        .to_csv(OUT_DIR / f"pairs_{name}.csv", index=False, float_format="%.4g")
pd.DataFrame([dict(test=r["test"]["name"], config=r["test"]["config"], **r["group"]) for r in results]) \
    .to_csv(OUT_DIR / "group_metrics.csv", index=False, float_format="%.4g")
print(f"\nSaved CSV files in {OUT_DIR}")


# --- LaTeX summary tables ----------------------------------------------------------------------------------
def tex(s):
    return str(s).replace("_", r"\_")


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    return "--" if v is None or not np.isfinite(v) else f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


def latex_table(name, res):
    """Rows = metrics, columns = (mean, min, max, std) over runs per configuration, then group metrics."""
    configs = [r["test"]["config"] for r in res]
    dfs = [pd.DataFrame(r["rows"]).drop(columns=["run"]) for r in res]
    metrics = list(dict.fromkeys(m for df in dfs for m in df.columns))
    lines = [f"% {res[0]['test']['title']}  ({name})",
             r"\begin{tabular}{l" + " rrrr" * len(res) + "}", r"\toprule",
             "Metric & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{tex(cfg)}}}" for cfg in configs) + r" \\",
             " & " + " & ".join(["mean & min & max & std"] * len(res)) + r" \\", r"\midrule"]
    for m in metrics:
        cells = []
        for df in dfs:
            if m not in df:
                cells += ["--"] * 4
                continue
            x = df[m].astype(float)
            if df[m].dtype == bool:                                    # count instead of statistics
                cells += [f"{int(x.sum())}/{len(x)}", "", "", ""]
            else:
                cells += [fmt(x.mean()), fmt(x.min()), fmt(x.max()), fmt(x.std(ddof=1))]
        lines.append(f"{tex(m)} & " + " & ".join(cells) + r" \\")
    # pair and group metrics: mean / min / max over pairs, single value for group metrics
    pair_keys = list(dict.fromkeys(k for r in res for p in r["pairs"] for k in p if k != "pair"))
    if pair_keys:
        lines.append(r"\midrule")
        for k in pair_keys:
            cells = []
            for r in res:
                x = np.array([p.get(k, np.nan) for p in r["pairs"]], float)
                cells += [fmt(np.nanmean(x)), fmt(np.nanmin(x)), fmt(np.nanmax(x)), "(pairs)"] if np.isfinite(x).any() else ["--"] * 4
            lines.append(f"{tex(k)} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for k in [k for k in res[0]["group"] if k not in ("n_runs", "window_end_s")]:
        lines.append(f"{tex(k)} & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{fmt(r['group'].get(k, np.nan))}}}"
                                                     for r in res) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


tables = [latex_table(name, [r for r in results if r["test"]["name"] == name])
          for name in dict.fromkeys(r["test"]["name"] for r in results)]
(OUT_DIR / "summary_tables.tex").write_text("\n\n".join(tables), encoding="utf-8")
print("\n" + "\n\n".join(tables))
print(f"\nSaved {OUT_DIR / 'summary_tables.tex'}")


# --- check the numbers already in the text ------------------------------------------------------------------
def get(name, config="-"):
    return next(r for r in results if r["test"]["name"] == name and r["test"]["config"] == config)


checks = []


def check(what, claimed, value, ok):
    checks.append((what, claimed, value, "ok" if ok else "MISMATCH"))


def pair_subset(res, n):
    """Pairs that only use the first n runs (the runs shown in the figure)."""
    return [p for p in res["pairs"] if max(int(s) for s in p["pair"].split("-")) <= n]


ls = get("sine_large")
lr = pd.DataFrame(ls["rows"])
t90 = lr["t_pass_90"]
check("large sine: theta passes 90 deg [s]", "2.2", f"{t90.min():.2f}-{t90.max():.2f} (mean {t90.mean():.2f})",
      abs(t90.mean() - 2.2) < 0.15)
div_all = sorted(p["t_div"] for p in ls["pairs"])
div_fig = sorted(p["t_div"] for p in pair_subset(ls, 3))
check("large sine: divergence per pair [s], all 10 pairs of 5 runs", "2.4 / 3.2 / 11.2",
      " / ".join(f"{v:.1f}" for v in div_all) + f"  (overall {ls['group']['t_div_overall']:.1f})",
      len(div_all) == 3 and np.allclose(div_all, [2.4, 3.2, 11.2], atol=0.15))
check("large sine: divergence per pair [s], runs 1-3 (figure)", "2.4 / 3.2 / 11.2",
      " / ".join(f"{v:.1f}" for v in div_fig), np.allclose(div_fig, [2.4, 3.2, 11.2], atol=0.15))
t180 = sorted(lr["t_pass_180"][:3])
check("large sine: (same values) vs first pass of 180 deg, runs 1-3", "2.4 / 3.2 / 11.2",
      " / ".join(f"{v:.1f}" for v in t180) + "  -> the text values are 180-deg passing times, not divergence",
      np.allclose(t180, [2.4, 3.2, 11.2], atol=0.15))
tr = lr["travelled_rev"]
check("large sine: total revolutions (first 30 s)", "28-34", f"{tr.min():.1f}-{tr.max():.1f}",
      abs(tr.min() - 28) < 0.5 and abs(tr.max() - 34) < 0.5)
nr = lr["net_rev"]
check("large sine: net rotation [rev]", "-8.1 to +6.6", f"{nr.min():+.1f} to {nr.max():+.1f}",
      abs(nr.min() + 8.1) < 0.15 and abs(nr.max() - 6.6) < 0.15)
mp = lr["max_abs_psi"]
check("large sine: max |psi| [deg], all 5 runs", "77", f"{mp.max():.1f}", abs(mp.max() - 77) < 1)
check("large sine: max |psi| [deg], runs 1-3 (figure)", "77", f"{mp[:3].max():.1f}", abs(mp[:3].max() - 77) < 1)

ss = get("sine_small", "balanced")
sr = pd.DataFrame(ss["rows"])
mt = sr["max_theta"]
check("small sine (balanced): max pitch [deg]", "6.9-7.6 (mean 7.2)",
      f"{mt.min():.1f}-{mt.max():.1f} (mean {mt.mean():.1f})",
      abs(mt.min() - 6.9) < 0.1 and abs(mt.max() - 7.6) < 0.1 and abs(mt.mean() - 7.2) < 0.1)
check("small sine (balanced): mean spread theta [deg]", "2.5", f"{ss['group']['spread_theta_mean']:.2f}",
      abs(ss["group"]["spread_theta_mean"] - 2.5) < 0.1)
rt = [p["r_theta"] for p in ss["pairs"]]
check("small sine (balanced): best theta correlation", "0.94",
      f"{max(rt):.2f} (pairs " + " / ".join(f"{p['pair']}: {p['r_theta']:.2f}" for p in ss["pairs"]) + ")",
      abs(max(rt) - 0.94) < 0.02)
rp = [p["r_psi"] for p in ss["pairs"]]
check("small sine (balanced): psi correlations", "0.63 / -0.05 / -0.39",
      " / ".join(f"{p['pair']}: {p['r_psi']:.2f}" for p in ss["pairs"]),
      np.allclose(sorted(rp), sorted([0.63, -0.05, -0.39]), atol=0.02))

push = [r for r in results if r["test"]["kind"] == "push"]
if push:
    rows_p = [row for r in push for row in r["rows"]]
    reached = [row[f"phi_reached_{PUSH_TARGET:.0f}"] or row[f"theta_reached_{PUSH_TARGET:.0f}"] for row in rows_p]
    check(f"push: reaches +-{PUSH_TARGET:.0f} deg", f"+-{PUSH_TARGET:.0f}",
          f"theta peaks {min(r['theta_peak'] for r in rows_p):+.1f}..{max(r['theta_peak'] for r in rows_p):+.1f}, "
          f"phi peaks {min(r['phi_peak'] for r in rows_p):+.1f}..{max(r['phi_peak'] for r in rows_p):+.1f} deg "
          f"({len(rows_p)} runs, balanced only)", all(reached))

print("\n=== Check of the numbers in the text " + "=" * 60)
for what, claimed, value, status in checks:
    print(f"[{status:8s}] {what}\n            text: {claimed}\n            data: {value}")
pd.DataFrame(checks, columns=["what", "text", "data", "status"]).to_csv(OUT_DIR / "checks.csv", index=False)

print("\n=== Method (onset detection) " + "=" * 60)
print(f"t = 0 at the first sample where |angle - start value| > {ONSET_THRESHOLD} deg, searched from "
      f"{CUT_START} s into the recording (9 Oct) or from {COMMAND_LEAD} s before the command starts (27 Oct); "
      f"angle = theta (q2), phi (q3) for the push test. Rest level = mean over "
      f"{REST_WINDOW[0]} .. {REST_WINDOW[1]} s. Runs compared on a {FS} Hz grid; spread = sample std over runs. "
      f"Divergence: per pair |theta_i - theta_j| > {DIVERGENCE_THRESHOLD} deg, overall std > {DIVERGENCE_THRESHOLD} deg.")

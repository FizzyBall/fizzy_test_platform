"""
Compare the IMU (ESP on the pendulum) with OptiTrack, and look at rotations / positions of any body
relative to any other body.

Press Run. A window opens:
  left  - every take under TAKE_ROOT, grouped by folder. Click ONE take to load it.
          Type in the filter box to narrow the list (every word must match), e.g. "09_10 10.17".
          Below the list: the IMU file. The best guess is picked for you (the IMU file name has the
          time the IMU log ENDED, so the file whose time is closest to the end of the take wins).
          Pick another one, or "(none)" to look at OptiTrack only.
  right - the plot, with on top:
          Body / relative to - what you look at, e.g. Pendulum relative to Frame, InnerRing relative
                               to OuterRing, or anything relative to "World" (OptiTrack's own axes).
          <-> swaps the two.
          View  - "angle"             rotation angle about AXIS (+ IMU if loaded)
                  "position"          x, y, z of Body's origin, in the axes of "relative to" [mm]
                  "angular speed |w|" check the sync (IMU vs OptiTrack)
                  "w per axis"        angular velocity per axis, IMU rotated into Body's axes
          Axis  - for "angle".
          Every change redraws straight away. Your choices are remembered (compare_imu_selection.json).

What happens with the IMU (only when an IMU file is chosen)
1. SYNC: finds the time offset between the two clocks by matching the angular speed |w|
   (this does not depend on how the IMU is mounted): first roughly, by sliding the whole IMU signal
   along the OptiTrack one, then precisely, in the SYNC_WINDOW after the motion starts.
2. MOUNT: finds how the IMU chip is rotated relative to Body, by matching the angular-velocity
   vectors in a short window after the start.
   The gyro measures rotation relative to the WORLD, so sync + mount always use Body's rotation
   relative to the world, whatever "relative to" is. The IMU angle is then expressed relative to
   "relative to", just like the OptiTrack one.
   The "match" in the status line says whether the IMU really sits on Body (> ~0.9 = yes).
"""
import json
import re
try:
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
except ImportError:   # no tkinter: the analysis functions still work, only the interactive window does not
    tk = ttk = FigureCanvasTkAgg = NavigationToolbar2Tk = None
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation as R
from scipy.signal import correlate, correlation_lags
from optitrack_io import load_take
import plot_takes_picker as ptp
import paths          # reused: find_takes() and matches() for the file list


# =============================================================================
# SETTINGS
# =============================================================================
TESTING_DATA = paths.DATA
TAKE_ROOT = TESTING_DATA / "OptiTrack"      # every "Take*.csv" below here shows up in the list
IMU_ROOT  = TESTING_DATA / "Fizzy_IMU"      # every IMU .csv below here can be picked
MAX_IMU_GAP = 120            # s; only auto-pick an IMU file whose time is this close to the end of the take

# Starting choices (all of these can be changed in the window)
BODY        = "Pendulum"     # Bodies in the setup: "Frame", "OuterRing", "InnerRing", "Pendulum"
RELATIVE_TO = "Frame"        # or "World"
VIEW        = "angle"        # "angle", "position", "angular speed |w|" or "w per axis"
AXIS        = "Z"            # "X", "Y" or "Z"

# Angle ----------------------------------------------------------------------
SEQ    = "YXZ"               # Euler sequence used to split the rotation into 3 angles
UNWRAP = True                # remove jumps of 360 deg

# Sync -----------------------------------------------------------------------
# "auto"  -> find the offset automatically
# a number -> use this offset [s]:  OptiTrack time = IMU time + OFFSET
OFFSET        = "auto"
START_SPEED   = 100          # deg/s; the motion "starts" when the IMU |w| first exceeds this; also the "moving" level
SYNC_WINDOW   = 4.0          # s after the start used to fine-tune the offset and fit the mounting
SYNC_SEARCH   = 1.0          # s; fine-tune searches +/- this around the start-based guess
# =============================================================================


FS = 200                     # Hz; common time grid used for syncing
VIEWS = ["angle", "position", "angular speed |w|", "w per axis"]
WORLD = "World"
NO_IMU = "(none)"
SELECTION_FILE = Path(__file__).with_name("compare_imu_selection.json")

C_OPT, C_IMU = "#2a78d6", "#eb6834"                      # OptiTrack blue, IMU orange
C_XYZ = ["#2a78d6", "#eb6834", "#1baf7a"]                # x, y, z


# --- loading -------------------------------------------------------------------

def load_imu(path):
    """IMU log -> (time [s], Rotation, gyro [rad/s] in sensor axes). Lines starting with # are skipped."""
    imu = pd.read_csv(path, comment="#")
    time = imu["t_s"].to_numpy()
    rot  = R.from_quat(imu[["qx", "qy", "qz", "qw"]].to_numpy())            # scalar-last, like scipy
    gyro = np.radians(imu[["gyro_x_dps", "gyro_y_dps", "gyro_z_dps"]].to_numpy())
    return time, rot, gyro


def take_end_time(path):
    """Wall-clock time at which the take ended, from the first line of the export."""
    with open(path) as f:
        parts = f.readline().strip().split(",")
    meta = dict(zip(parts[0::2], parts[1::2]))
    start = datetime.strptime(meta["Capture Start Time"], "%Y-%m-%d %I.%M.%S.%f %p")
    return start + timedelta(seconds=int(meta["Total Frames in Take"]) / float(meta["Capture Frame Rate"]))


def imu_time(path):
    """Time in the IMU file name, e.g. ..._20261009_101827_run4.csv -> 2026-10-09 10:18:27 (= end of the log)."""
    m = re.search(r"(\d{8}_\d{6})", path.name)
    return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S") if m else None


def find_imu_files(root):
    """{path: time} of every IMU log under root."""
    root = Path(root)
    if not root.is_dir():
        print(f"IMU folder not found: {root}  (only OptiTrack can be plotted)")
        return {}
    files = {p: imu_time(p) for p in root.rglob("*.csv") if not p.name.startswith("Take")}
    return {p: t for p, t in files.items() if t is not None}


def imu_candidates(take_path, imu_files, n=10):
    """The n IMU files closest in time to the end of the take: list of (path, seconds difference)."""
    try:
        end = take_end_time(take_path)
    except Exception as e:
        print(f"Could not read the start time of {take_path.name} ({e})")
        return []
    diffs = [(p, (t - end).total_seconds()) for p, t in imu_files.items()]
    return sorted(diffs, key=lambda x: abs(x[1]))[:n]


# --- rotations and positions ------------------------------------------------------

def bodies_in(rb):
    return sorted(c[:-3] for c in rb.columns if c.endswith("_qw"))


def get_rotation(rb, body):
    """Rotation of body relative to the world. "World" itself -> no rotation."""
    if body == WORLD:
        return R.identity(len(rb))
    return R.from_quat(rb[[f"{body}_qx", f"{body}_qy", f"{body}_qz", f"{body}_qw"]].to_numpy())


def get_position(rb, body):
    """Position [mm] of body's origin in world axes. "World" itself -> 0."""
    if body == WORLD:
        return np.zeros((len(rb), 3))
    return rb[[f"{body}_x", f"{body}_y", f"{body}_z"]].to_numpy()


def relative_position(rb, body, relative_to):
    """Position [mm] of body's origin seen from relative_to: measured from its origin, in its axes."""
    diff = get_position(rb, body) - get_position(rb, relative_to)
    return get_rotation(rb, relative_to).inv().apply(diff)


def body_rate(rot, time):
    """Angular velocity [rad/s] in the body's own axes, from a series of orientations."""
    w = (rot[:-1].inv() * rot[1:]).as_rotvec() / np.diff(time)[:, None]
    return np.vstack([w, w[-1]])


def angle(rot, seq, axis, unwrap):
    eul = rot.as_euler(seq)
    if unwrap:
        eul = np.unwrap(eul, axis=0)
    return np.degrees(eul[:, seq.index(axis)])


# --- sync and mount -----------------------------------------------------------------

def smooth_on_grid(t, y, grid, n=10):
    """Interpolate y onto grid and smooth it with an n-sample moving average."""
    return np.convolve(np.interp(grid, t, y), np.ones(n) / n, mode="same")


def first_above(t, y, level):
    above = y > level
    return t[np.argmax(above)] if above.any() else None


def find_offset(t_opt, w_opt, t_imu, w_imu):
    """OFFSET such that OptiTrack time = IMU time + OFFSET."""
    g_opt = np.arange(t_opt[0], t_opt[-1], 1 / FS)
    g_imu = np.arange(t_imu[0], t_imu[-1], 1 / FS)
    s_opt = smooth_on_grid(t_opt, np.linalg.norm(w_opt, axis=1), g_opt)
    s_imu = smooth_on_grid(t_imu, np.linalg.norm(w_imu, axis=1), g_imu)

    # 1. coarse: slide the whole IMU |w| along the whole OptiTrack |w| and take the best overlap.
    #    (Lining up the first movement fails when someone bumps the setup at the start of a take.)
    xc   = correlate(s_opt - s_opt.mean(), s_imu - s_imu.mean(), mode="full", method="fft")
    lags = correlation_lags(len(s_opt), len(s_imu), mode="full")
    guess = g_opt[0] - g_imu[0] + lags[np.argmax(xc)] / FS

    # start of the motion, from the IMU (it always starts with a still baseline)
    level = np.radians(START_SPEED)
    s0_imu = first_above(g_imu, s_imu, level)
    if s0_imu is None:
        raise RuntimeError(f"IMU |w| never exceeds {START_SPEED} deg/s; lower START_SPEED")

    # 2. fine: best match of |w| in the SYNC_WINDOW after the start
    win = (g_imu >= s0_imu - 0.5) & (g_imu <= s0_imu + SYNC_WINDOW)
    best = (-2, guess)
    for off in np.arange(guess - SYNC_SEARCH, guess + SYNC_SEARCH, 1 / FS):
        c = np.corrcoef(s_imu[win], np.interp(g_imu[win] + off, g_opt, s_opt))[0, 1]
        if c > best[0]:
            best = (c, off)
    s0_opt = s0_imu + best[1]                            # the same moment on the OptiTrack clock
    print(f"Sync: motion starts at IMU {s0_imu:.2f} s / OptiTrack {s0_opt:.2f} s; "
          f"offset {best[1]:.3f} s (match {best[0]:.2f})")
    return best[1], s0_opt, best[0]


def fit_mount(w_imu, w_opt):
    """Rotation matrix A with w_opt ≈ A @ w_imu (Kabsch). A turns IMU axes into rigid-body axes."""
    H = w_imu.T @ w_opt
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def compare_with_imu(t_opt, R_body, R_ref, w_opt, imu_path):
    """Sync + mount the IMU to the body. R_body / R_ref are relative to the world, w_opt = body rate
    (what a gyro measures). Returns a dict with everything the plots need."""
    t_imu, R_imu, gyro = load_imu(imu_path)

    if OFFSET == "auto":
        offset, t_start, sync_corr = find_offset(t_opt, w_opt, t_imu, gyro)
    else:
        offset, t_start, sync_corr = OFFSET, None, np.nan
    t_imu_on_opt = t_imu + offset                        # IMU time on the OptiTrack clock

    # IMU samples on the OptiTrack time stamps (only where both exist)
    both = (t_opt >= t_imu_on_opt[0]) & (t_opt <= t_imu_on_opt[-1])
    if both.sum() < 10:
        raise RuntimeError("the IMU log and the take don't overlap in time")
    t      = t_opt[both]
    gyro_i = np.column_stack([np.interp(t, t_imu_on_opt, gyro[:, k]) for k in range(3)])
    w_o    = w_opt[both]

    # mounting, fitted in the window after the start
    if t_start is None:
        t_start = t[0]
    fit = (t >= t_start) & (t <= t_start + SYNC_WINDOW)
    A = fit_mount(gyro_i[fit], w_o[fit])
    gyro_rb = gyro_i @ A.T                               # IMU gyro in rigid-body axes
    rms = np.degrees(np.sqrt(np.mean(np.sum((gyro_rb[fit] - w_o[fit]) ** 2, axis=1))))
    print(f"Mount: IMU axes -> body axes, euler xyz = "
          f"{np.round(R.from_matrix(A).as_euler('xyz', degrees=True), 1)} deg; fit error {rms:.0f} deg/s rms")

    # how well do the two agree? Only samples OUTSIDE the fitting window (so the fit can't flatter itself),
    # and only while moving (|w| above START_SPEED). 1.00 = identical; same run should be > ~0.9
    moving = np.linalg.norm(w_o, axis=1) > np.radians(START_SPEED)
    test = moving & ~fit
    if test.sum() < 10:
        raise RuntimeError("almost no movement outside the fitting window to compare")
    corr = np.array([np.corrcoef(gyro_rb[test, k], w_o[test, k])[0, 1] for k in range(3)])
    rmse = np.degrees(np.sqrt(np.mean((gyro_rb[test] - w_o[test]) ** 2, axis=0)))     # deg/s, per axis
    match = corr.mean()
    print(f"Outside the fit window, while moving: correlation x,y,z {np.round(corr, 3)}, "
          f"RMSE x,y,z {np.round(rmse, 1)} deg/s")

    # IMU orientation in OptiTrack terms: R_body ≈ W * R_imu * M, with M = A^-1 (mount) and W = world offset
    M = R.from_matrix(A).inv()
    q = R_imu.as_quat()
    flip = np.cumsum(np.r_[0, np.sum(q[1:] * q[:-1], axis=1) < 0]) % 2 == 1        # keep quaternion signs continuous,
    q[flip] *= -1                                                                   # so interpolating between them is safe
    R_imu_on = R.from_quat(np.column_stack([np.interp(t, t_imu_on_opt, q[:, k]) for k in range(4)]))
    W = (R_body[both][fit] * (R_imu_on[fit] * M).inv()).mean()
    R_imu_rel = R_ref[both].inv() * W * R_imu_on * M     # IMU's estimate of body, relative to RELATIVE_TO

    return dict(offset=offset, t_start=t_start, t=t, w_o=w_o, gyro_rb=gyro_rb, R_imu_rel=R_imu_rel,
                t_imu_on_opt=t_imu_on_opt, gyro_norm=np.linalg.norm(gyro, axis=1), match=match, rms=rms,
                sync_corr=sync_corr, corr=corr, rmse=rmse, n_test=int(test.sum()),
                speed_rms=np.degrees(np.sqrt(np.mean(np.sum(w_o[test] ** 2, axis=1)))),
                mount_euler=R.from_matrix(A).as_euler("xyz", degrees=True))


def analyse(rb, imu_path, body, relative_to):
    """Everything needed for the plots of one take + IMU file + pair of bodies."""
    t_opt  = rb["time"].to_numpy()
    R_body = get_rotation(rb, body)
    R_ref  = get_rotation(rb, relative_to)
    d = dict(body=body, ref=relative_to, t_opt=t_opt,
             R_rel=R_ref.inv() * R_body,
             pos=relative_position(rb, body, relative_to),
             w_opt=body_rate(R_body, t_opt))             # relative to the world: what a gyro measures
    if imu_path is not None:
        try:
            d["imu"] = compare_with_imu(t_opt, R_body, R_ref, d["w_opt"], imu_path)
        except Exception as e:
            print(f"IMU comparison failed: {e}")
            d["imu_error"] = str(e)
    return d


# --- drawing -------------------------------------------------------------------------

def draw(fig, d, view, axis, title):
    """Draw one view of the analysis d into fig."""
    fig.clear()
    imu = d.get("imu")
    body, ref = d["body"], d["ref"]

    def finish(ax):
        if imu is not None:
            ax.axvspan(imu["t_start"], imu["t_start"] + SYNC_WINDOW, color="gray", alpha=0.15,
                       label="sync / mount window")
        ax.grid(alpha=0.3)

    if view == "angle":
        ax = fig.add_subplot(111)
        ax.plot(d["t_opt"], angle(d["R_rel"], SEQ, axis, UNWRAP), lw=1, color=C_OPT, label=f"OptiTrack {body}")
        if imu is not None:
            ax.plot(imu["t"], angle(imu["R_imu_rel"], SEQ, axis, UNWRAP), lw=1, color=C_IMU, label="IMU")
        finish(ax)
        ax.set_title(f"{body} rot{axis} relative to {ref}   {title}", loc="left", fontsize=10)
        ax.set_ylabel("angle [deg]")
        axs = [ax]

    elif view == "position":
        axs = fig.subplots(3, 1, sharex=True)
        for k, ax in enumerate(axs):
            ax.plot(d["t_opt"], d["pos"][:, k], lw=1, color=C_XYZ[k])
            finish(ax)
            ax.set_ylabel(f"{'xyz'[k]} [mm]")
        axs[0].set_title(f"Position of {body} in {ref} axes   {title}", loc="left", fontsize=10)

    elif view == "angular speed |w|":
        ax = fig.add_subplot(111)
        ax.plot(d["t_opt"], np.degrees(np.linalg.norm(d["w_opt"], axis=1)), lw=0.8, color=C_OPT,
                label=f"OptiTrack {body}")
        if imu is not None:
            ax.plot(imu["t_imu_on_opt"], np.degrees(imu["gyro_norm"]), lw=0.8, color=C_IMU, label="IMU gyro")
        finish(ax)
        ax.set_title(f"Angular speed |w| of {body} (relative to the world)   {title}", loc="left", fontsize=10)
        ax.set_ylabel("deg/s")
        axs = [ax]

    elif view == "w per axis":
        axs = fig.subplots(3, 1, sharex=True)
        for k, ax in enumerate(axs):
            ax.plot(d["t_opt"], np.degrees(d["w_opt"][:, k]), lw=0.8, color=C_OPT, label=f"OptiTrack {body}")
            if imu is not None:
                ax.plot(imu["t"], np.degrees(imu["gyro_rb"][:, k]), lw=0.8, color=C_IMU, label="IMU gyro, rotated")
            finish(ax)
            ax.set_ylabel(f"w{'xyz'[k]} [deg/s]")
        axs[0].set_title(f"Angular velocity in {body} axes (relative to the world)   {title}", loc="left", fontsize=10)

    axs[-1].set_xlabel("OptiTrack time [s]")
    if axs[0].get_legend_handles_labels()[0]:
        axs[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()


# --- the window -----------------------------------------------------------------------

class Window:
    def __init__(self, take_root, rels, imu_files):
        self.root = Path(take_root)
        self.rels = rels
        self.imu_files = imu_files
        self.take = None                                 # rel path of the loaded take
        self.imu_choices = {}                            # text in the IMU box -> path (or None)
        self.rb_cache, self.result_cache = {}, {}

        saved = self.load_selection()
        self.imu_for_take = saved.get("imu_for_take", {})    # IMU files you picked by hand, per take

        self.win = tk.Tk()
        self.win.title("Compare IMU with OptiTrack")
        self.win.geometry("1450x750")
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        # left: filter + take list + IMU file -----------------------------------
        left = ttk.Frame(self.win, padding=6)
        left.pack(side="left", fill="y")

        ttk.Label(left, text="Filter (all words must match):").pack(anchor="w")
        self.filter = tk.StringVar(value="")
        entry = ttk.Entry(left, textvariable=self.filter, width=50)
        entry.pack(fill="x", pady=(0, 6))
        self.filter.trace_add("write", lambda *_: self.rebuild())

        frame = ttk.Frame(left)
        frame.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(frame, show="tree", selectmode="browse")
        self.tree.column("#0", width=380)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)

        ttk.Label(left, text="IMU file (time difference to the end of the take):").pack(anchor="w", pady=(8, 0))
        self.imu = tk.StringVar(value=NO_IMU)
        self.imu_box = ttk.Combobox(left, textvariable=self.imu, state="readonly", width=60)
        self.imu_box.pack(fill="x")
        self.imu_box.bind("<<ComboboxSelected>>", self.on_imu_picked)

        # right: choices + plot -------------------------------------------------
        right = ttk.Frame(self.win, padding=6)
        right.pack(side="left", fill="both", expand=True)

        bar = ttk.Frame(right)
        bar.pack(fill="x", pady=(0, 4))
        self.body = tk.StringVar(value=saved.get("body", BODY))
        self.ref  = tk.StringVar(value=saved.get("ref", RELATIVE_TO))
        self.view = tk.StringVar(value=saved.get("view", VIEW))
        self.axis = tk.StringVar(value=saved.get("axis", AXIS))
        self.body_box = self.combo(bar, "Body", self.body, [BODY], 12)
        ttk.Button(bar, text="\u21c4", width=3, command=self.swap).pack(side="left", padx=(0, 4))   # ⇄
        self.ref_box  = self.combo(bar, "relative to", self.ref, [WORLD, RELATIVE_TO], 12)
        self.combo(bar, "    View", self.view, VIEWS, 18)
        self.combo(bar, "Axis", self.axis, ["X", "Y", "Z"], 4)

        self.fig = Figure(figsize=(9, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        NavigationToolbar2Tk(self.canvas, right).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.status = ttk.Label(right, text="", foreground="gray")
        self.status.pack(anchor="w")

        self.rebuild()
        last = saved.get("take")
        if last and self.tree.exists("T:" + last):       # open last time's take straight away
            self.tree.selection_set("T:" + last)
            self.tree.see("T:" + last)
        else:
            self.plot()
        entry.focus_set()

    def combo(self, parent, label, var, values, width):
        """Label + drop-down list that redraws the plot when you pick something."""
        ttk.Label(parent, text=label).pack(side="left", padx=(6, 2))
        box = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=width)
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", lambda e: self.plot())
        return box

    # --- remembering choices ---
    def load_selection(self):
        try:
            return json.loads(SELECTION_FILE.read_text())
        except Exception:
            return {}

    def save_selection(self):
        try:
            SELECTION_FILE.write_text(json.dumps(
                {"take": self.take.as_posix() if self.take else None, "body": self.body.get(),
                 "ref": self.ref.get(), "view": self.view.get(), "axis": self.axis.get(),
                 "imu_for_take": self.imu_for_take}, indent=1))
        except Exception as e:
            print(f"Could not save selection: {e}")

    def close(self):
        self.save_selection()
        self.win.quit()
        self.win.destroy()

    # --- the take list ---
    def rebuild(self):
        """Fill the list with the takes that match the filter."""
        self.tree.delete(*self.tree.get_children())
        words = self.filter.get().lower().split()
        filtering = bool(words)
        for rel in self.rels:
            if not ptp.matches(rel, words):
                continue
            parent = ""
            for k in range(len(rel.parts) - 1):         # make the folder nodes on the way down
                fid = "D:" + "/".join(rel.parts[:k + 1])
                if not self.tree.exists(fid):
                    self.tree.insert(parent, "end", iid=fid, text=rel.parts[k], open=filtering)
                parent = fid
            self.tree.insert(parent, "end", iid="T:" + rel.as_posix(), text=rel.stem.replace("Take ", ""))
        if self.take and self.tree.exists("T:" + self.take.as_posix()):    # keep showing the loaded take
            self.tree.selection_set("T:" + self.take.as_posix())
            self.tree.see("T:" + self.take.as_posix())

    def on_select(self, event=None):
        sel = self.tree.selection()
        if not sel or not sel[0].startswith("T:"):
            return                                       # a folder: just opens / closes
        rel = Path(sel[0][2:])
        if rel == self.take:
            return
        self.take = rel
        self.set_status(f"Loading {rel.name} ...")
        try:
            rb = self.load_rb(rel)
        except Exception as e:
            self.set_status(f"Could not read {rel.name}: {e}")
            return

        # bodies of this take in the drop-downs (keep the current choice if this take has it too)
        bodies = bodies_in(rb)
        self.body_box["values"] = bodies
        self.ref_box["values"] = [WORLD] + bodies
        if self.body.get() not in bodies:
            self.body.set(bodies[0])
        if self.ref.get() not in [WORLD] + bodies:
            self.ref.set(WORLD)

        # IMU files closest in time; the one you picked by hand last time, else the closest
        self.imu_choices = {NO_IMU: None}
        for p, dt in imu_candidates(self.root / rel, self.imu_files):
            self.imu_choices[f"{p.name}   ({dt:+.0f} s)"] = p
        self.imu_box["values"] = list(self.imu_choices)
        by_hand = self.imu_for_take.get(rel.as_posix())
        texts = list(self.imu_choices)
        if by_hand is not None:
            pick = next((s for s, p in self.imu_choices.items() if (p.name if p else NO_IMU) == by_hand), NO_IMU)
        elif len(texts) > 1 and abs(imu_candidates(self.root / rel, self.imu_files, 1)[0][1]) <= MAX_IMU_GAP:
            pick = texts[1]
        else:
            pick = NO_IMU
        self.imu.set(pick)
        self.plot()

    def on_imu_picked(self, event=None):
        if self.take is not None:
            p = self.imu_choices.get(self.imu.get())
            self.imu_for_take[self.take.as_posix()] = p.name if p else NO_IMU
        self.plot()

    def swap(self):
        if self.ref.get() == WORLD:
            self.set_status("Can't swap: 'World' is not a body")
            return
        b, r = self.body.get(), self.ref.get()
        self.body.set(r)
        self.ref.set(b)
        self.plot()

    # --- plotting ---
    def load_rb(self, rel):
        if rel not in self.rb_cache:
            self.rb_cache[rel] = load_take(self.root / rel)[1]
        return self.rb_cache[rel]

    def set_status(self, text):
        self.status.config(text=text)
        self.win.update_idletasks()

    def plot(self):
        if self.take is None:
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            ax.text(0.5, 0.5, "Click a take on the left", ha="center", va="center", color="gray",
                    transform=ax.transAxes)
            ax.set_axis_off()
            self.canvas.draw()
            return

        body, ref = self.body.get(), self.ref.get()
        if body == ref:
            self.set_status("Body and 'relative to' are the same; pick two different ones")
            return
        imu_path = self.imu_choices.get(self.imu.get())
        self.win.config(cursor="watch")
        self.set_status("Working ...")
        try:
            key = (self.take, imu_path, body, ref)
            if key not in self.result_cache:
                self.result_cache[key] = analyse(self.load_rb(self.take), imu_path, body, ref)
            d = self.result_cache[key]
            title = f"({self.take.stem.replace('Take ', '')})"
            draw(self.fig, d, self.view.get(), self.axis.get(), title)
            if "imu" in d:
                i = d["imu"]
                summary = (f"IMU: offset {i['offset']:.3f} s, mount fit error {i['rms']:.0f} deg/s rms | "
                           f"outside fit window: correlation x,y,z {np.round(i['corr'], 3)}, "
                           f"RMSE x,y,z {np.round(i['rmse'], 1)} deg/s")
                if i["match"] < 0.8:
                    summary += "  -> low: not the same run, IMU not on this body, or the sync is off"
            elif "imu_error" in d:
                summary = f"IMU comparison failed: {d['imu_error']}  (OptiTrack only)"
            else:
                summary = "OptiTrack only"
        except Exception as e:                           # e.g. a body without data
            print(f"Plot failed: {e}")
            summary = f"Plot failed: {e}"
        self.canvas.draw()
        self.set_status(summary)
        self.win.config(cursor="")
        self.save_selection()


# --- main --------------------------------------------------------------------
if __name__ == "__main__":
    rels = ptp.find_takes(TAKE_ROOT)
    imu_files = find_imu_files(IMU_ROOT)
    print(f"Found {len(rels)} take(s) under {TAKE_ROOT} and {len(imu_files)} IMU file(s) under {IMU_ROOT}")
    Window(TAKE_ROOT, rels, imu_files)
    tk.mainloop()

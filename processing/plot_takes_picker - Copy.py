"""
Tick the takes you want in a list and plot them. Same plot as plot_takes.py.

Press Run. A window opens:
  left  - every take under ROOT, grouped by folder.
          * Click a take to tick / untick it.
          * Click a folder to tick / untick everything inside it.
          * Click the small arrow in front of a folder to open or close it.
          * Type in the filter box to narrow the list. Every word must appear
            somewhere in the folder path or file name, e.g.  "09_10 minus1"  or  "10.17".
  right - the plot. Press "Plot" (or Enter) to redraw it with the ticked takes.

Your ticks are remembered for next time (in plot_takes_picker_selection.json).
WHAT is plotted (bodies, axis, alignment, ...) is set in SETTINGS below, like in plot_takes.py.
Change a setting -> close the window -> press Run again.
"""
import json
try:
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
except ImportError:   # no tkinter: the analysis functions still work, only the interactive window does not
    tk = ttk = FigureCanvasTkAgg = NavigationToolbar2Tk = None
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation as R
from scipy.signal import find_peaks
from optitrack_io import load_take
import paths


# =============================================================================
# SETTINGS
# =============================================================================

# 1. Where the takes are -------------------------------------------------------
# Every "Take*.csv" in this folder and all its subfolders shows up in the list.
ROOT = str(paths.OPTITRACK)

# Part of each take to use, in seconds of the recording's own time.
#   CUT_START = 10     -> drop the first 10 s
#   CUT_END   = None   -> keep everything up to the end (or e.g. 40 -> drop everything after 40 s)
CUT_START = 10
CUT_END   = 32

# 2. Which bodies, relative to which ----------------------------------------
# Bodies in the setup: "Frame", "OuterRing", "InnerRing", "Pendulum"
BODIES      = ['InnerRing']   # the bodies whose rotation you want to see
RELATIVE_TO = "OuterRing"        # the body they are measured against

# 3. Which axis -------------------------------------------------------------
AXIS = "Z"                   # "X", "Y" or "Z"
SEQ  = "YXZ"                 # Euler sequence used to split the rotation into 3 angles
UNWRAP = True                # remove jumps of 360 deg (e.g. +179 -> -179)

# 4. Time alignment (same options as plot_takes.py) -------------------------
#   "none", "threshold", "jump" or "settle"
ALIGN = "threshold"

THRESHOLD   = 2             # deg  (for "threshold")
JUMP_SIZE   = 5              # deg  (for "jump")
JUMP_WINDOW = 0.4            # s    (for "jump")
FLAT_TIME   = 0.8            # s    (for "jump")
FLAT_BAND   = 3.0            # deg  (for "jump")
JUMP_T0     = "start"        #      (for "jump")  "start" or "end"
SETTLE_BAND = 2              # deg  (for "settle")
SETTLE_TAIL = 1.0            # s    (for "settle")

# 5. Zero level -------------------------------------------------------------
#   "first", "onset", "end" or "none"
ZERO = "onset"
ZERO_WINDOW = 0.2            # s; length of the average used by "onset"

# =============================================================================


SELECTION_FILE = Path(__file__).with_name("plot_takes_picker_selection.json")

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#7a5cd6", "#c23b3b", "#3bb5c2", "#8a8a8a"]
LINESTYLES = ["-", "--", ":", "-."]

BOX_ON, BOX_OFF, BOX_SOME = "\u2611", "\u2610", "\u25a3"     # ☑ ☐ ▣


# --- finding the takes --------------------------------------------------------

def find_takes(root):
    """All Take*.csv files under root, as paths relative to root (sorted)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"ROOT folder not found: {root}")
    files = sorted(p.relative_to(root) for p in root.rglob("Take*.csv"))
    if not files:
        raise FileNotFoundError(f"No 'Take*.csv' files anywhere under {root}")
    return files


def matches(rel, words):
    """True if every word of the filter appears in the path (not case sensitive)."""
    text = rel.as_posix().lower()
    return all(w in text for w in words)


def short_labels(rels):
    """Legend label per take: the path below the folder all selected takes share,
    without 'Take '. One folder -> just '2026-10-09 10.17.35 AM'."""
    parents = [r.parent.parts for r in rels]
    n = 0                                               # number of shared leading folders
    while all(len(p) > n for p in parents) and len({p[n] for p in parents}) == 1:
        n += 1
    labels = []
    for r in rels:
        rest = list(r.parent.parts[n:]) + [r.stem.replace("Take ", "")]
        labels.append("/".join(rest))
    common = "/".join(parents[0][:n]) if parents else ""
    return labels, common


# --- angles (same as plot_takes.py) ---------------------------------------------

def get_rotation(rb, body):
    """All quaternions of one body as a scipy Rotation object."""
    cols = [f"{body}_qx", f"{body}_qy", f"{body}_qz", f"{body}_qw"]
    missing = [c for c in cols if c not in rb.columns]
    if missing:
        bodies = sorted({c[:-3] for c in rb.columns if c.endswith("_qw")})
        raise KeyError(f"Body '{body}' not found. Bodies in this take: {bodies}")
    return R.from_quat(rb[cols].to_numpy())


def relative_angle(rb, body, relative_to, axis, seq, unwrap):
    """Angle [deg] of `body` about `axis`, measured relative to `relative_to`."""
    rel = get_rotation(rb, relative_to).inv() * get_rotation(rb, body)
    eul = rel.as_euler(seq)
    if unwrap:
        eul = np.unwrap(eul, axis=0)
    return np.degrees(eul[:, seq.index(axis)])


# --- alignment (same as plot_takes.py) ------------------------------------------

def onset_threshold(time, angle, threshold):
    above = np.abs(angle - angle[0]) > threshold
    return int(np.argmax(above)) if above.any() else None


def onset_jump(time, angle, jump_size, window, flat_time, flat_band, t0_at):
    dt = np.median(np.diff(time))
    w  = max(1, int(round(window / dt)))
    nf = int(round(flat_time / dt))
    if len(angle) <= w:
        return None

    change = np.abs(angle[w:] - angle[:-w])
    candidates = np.where(change > jump_size)[0]

    n = max(1, int(round(0.03 / dt)))
    smooth = np.convolve(angle, np.ones(n) / n, mode="same")
    speed  = np.abs(np.gradient(smooth, time))

    skip_until = -1
    for k in candidates:
        if k <= skip_until:
            continue
        seg  = speed[k:k + w + 1]
        peak = seg.max()
        top  = k + int(np.argmax(seg))
        start = top
        while start > 0 and speed[start] > 0.1 * peak:
            start -= 1
        end = top
        while end < len(speed) - 1 and speed[end] > 0.1 * peak:
            end += 1
        if nf > 0:
            flat = angle[end:end + nf]
            if len(flat) < nf or np.ptp(flat) > flat_band:
                skip_until = end
                continue
        return start if t0_at == "start" else end
    return None


def onset_settle(time, angle, band, tail):
    final = np.mean(angle[time >= time[-1] - tail])
    x = np.abs(angle - final)
    dt = np.median(np.diff(time))
    peaks, _ = find_peaks(x, distance=max(1, int(round(0.1 / dt))))
    peaks = peaks[x[peaks] > band / 2]
    if len(peaks) < 2:
        return None
    above = np.where(x[peaks] > band)[0]
    if len(above) == 0 or above[-1] == len(peaks) - 1:
        return None
    a, b = peaks[above[-1]], peaks[above[-1] + 1]
    frac = (x[a] - band) / (x[a] - x[b])
    return int(round(a + frac * (b - a)))


def find_t0(time, angle):
    if ALIGN == "threshold":
        return onset_threshold(time, angle, THRESHOLD)
    if ALIGN == "jump":
        return onset_jump(time, angle, JUMP_SIZE, JUMP_WINDOW, FLAT_TIME, FLAT_BAND, JUMP_T0)
    if ALIGN == "settle":
        return onset_settle(time, angle, SETTLE_BAND, SETTLE_TAIL)
    raise ValueError(f"Unknown ALIGN '{ALIGN}'")


def zero_level(time, angle, i0):
    if ZERO == "first":
        return angle[0]
    if ZERO == "onset":
        if i0 is None:
            return angle[0]
        mask = (time >= time[i0] - ZERO_WINDOW) & (time <= time[i0])
        return np.mean(angle[mask])
    if ZERO == "end":
        return np.mean(angle[time >= time[-1] - SETTLE_TAIL])
    return 0.0


# --- plotting ---------------------------------------------------------------------

_cache = {}                                             # path -> rb, so each take is read only once


def load_cached(path):
    if path not in _cache:
        _cache[path] = load_take(path)[1]
    return _cache[path]


def draw(fig, root, rels, status=print):
    """Draw the ticked takes (rels, relative to root) into fig. Returns a short summary."""
    fig.clear()
    ax = fig.add_subplot(111)
    if not rels:
        ax.text(0.5, 0.5, "Tick one or more takes and press Plot", ha="center", va="center",
                color="gray", transform=ax.transAxes)
        ax.set_axis_off()
        return "nothing ticked"

    labels, common = short_labels(rels)
    several_bodies = len(BODIES) > 1
    skipped = []
    plotted = 0

    for i, (rel, take) in enumerate(zip(rels, labels)):
        path = Path(root) / rel
        status(f"Loading {i + 1}/{len(rels)}: {rel.name}")
        try:
            rb = load_cached(path)
        except Exception as e:                          # broken / half-exported file
            print(f"{rel}: could not be read ({e})")
            skipped.append(rel.name)
            continue

        keep = rb["time"] >= CUT_START
        if CUT_END is not None:
            keep &= rb["time"] <= CUT_END
        rb = rb[keep].reset_index(drop=True)
        if len(rb) < 2:
            print(f"{rel}: nothing left after cutting to {CUT_START}-{CUT_END} s, skipped")
            skipped.append(rel.name)
            continue

        time = rb["time"].to_numpy()
        angles = {body: relative_angle(rb, body, RELATIVE_TO, AXIS, SEQ, UNWRAP) for body in BODIES}

        i0 = None
        if ALIGN != "none":
            i0 = find_t0(time, angles[BODIES[0]])
            if i0 is None:
                print(f"{rel}: no {ALIGN} point found for {BODIES[0]}, skipped")
                skipped.append(rel.name)
                continue
            print(f"{rel}: t = 0 at {time[i0]:.2f} s")

        t_plot = time - time[i0] if i0 is not None else time

        for j, body in enumerate(BODIES):
            y = angles[body] - zero_level(time, angles[body], i0)
            if several_bodies:
                color = COLORS[j % len(COLORS)]
                style = LINESTYLES[i % len(LINESTYLES)]
                label = f"{body}  ({take})" if len(rels) > 1 else body
            else:
                color = COLORS[i % len(COLORS)]
                style = "-"
                label = take
            ax.plot(t_plot, y, color=color, linestyle=style, linewidth=1.2, label=label)
        plotted += 1

    xlabels = {"none": "time [s]",
               "threshold": "time since threshold crossing [s]",
               "jump": f"time since {JUMP_T0} of jump [s]",
               "settle": "time relative to settling [s]"}
    if ALIGN != "none":
        ax.axvline(0, color="gray", linewidth=1, linestyle="--")
    where = f"   ({common})" if common else ""
    ax.set_title(f"{', '.join(BODIES)}: rot{AXIS} relative to {RELATIVE_TO}{where}", loc="left", fontsize=10)
    ax.set_xlabel(xlabels[ALIGN])
    ax.set_ylabel("angle [deg]")
    ax.grid(alpha=0.3)
    if plotted:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()

    summary = f"Plotted {plotted} take(s)"
    if skipped:
        summary += f", skipped {len(skipped)}: {', '.join(skipped)} (see terminal)"
    return summary


# --- the window -------------------------------------------------------------------

class Picker:
    def __init__(self, root, rels):
        self.root = Path(root)
        self.rels = rels
        self.checked = set()                            # ticked takes, as posix strings
        self.items = {}                                 # tree item id -> rel (takes only)

        saved = self.load_selection()
        known = {r.as_posix() for r in rels}
        self.checked = {s for s in saved.get("checked", []) if s in known}

        self.win = tk.Tk()
        self.win.title("Plot takes")
        self.win.geometry("1400x700")
        self.win.protocol("WM_DELETE_WINDOW", self.close)

        # left: filter + tree + buttons
        left = ttk.Frame(self.win, padding=6)
        left.pack(side="left", fill="y")

        ttk.Label(left, text="Filter (all words must match):").pack(anchor="w")
        self.filter = tk.StringVar(value="")
        entry = ttk.Entry(left, textvariable=self.filter, width=50)
        entry.pack(fill="x", pady=(0, 6))
        self.filter.trace_add("write", lambda *_: self.rebuild())

        frame = ttk.Frame(left)
        frame.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(frame, show="tree", selectmode="none")
        self.tree.column("#0", width=380)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<Button-1>", self.on_click)

        buttons = ttk.Frame(left)
        buttons.pack(fill="x", pady=(6, 0))
        ttk.Button(buttons, text="Tick shown", command=lambda: self.set_shown(True)).pack(side="left")
        ttk.Button(buttons, text="Untick shown", command=lambda: self.set_shown(False)).pack(side="left", padx=4)
        ttk.Button(buttons, text="Untick all", command=self.untick_all).pack(side="left")
        ttk.Button(buttons, text="Plot", command=self.plot).pack(side="right")
        self.count = ttk.Label(left, text="")
        self.count.pack(anchor="w", pady=(4, 0))

        # right: the plot
        right = ttk.Frame(self.win, padding=6)
        right.pack(side="left", fill="both", expand=True)
        self.fig = Figure(figsize=(9, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        NavigationToolbar2Tk(self.canvas, right).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.status = ttk.Label(right, text="", foreground="gray")
        self.status.pack(anchor="w")

        self.win.bind("<Return>", lambda e: self.plot())
        self.rebuild()
        self.plot()                                     # show last time's selection straight away
        entry.focus_set()

    # --- remembering the selection ---
    def load_selection(self):
        try:
            return json.loads(SELECTION_FILE.read_text())
        except Exception:
            return {}

    def save_selection(self):
        try:
            SELECTION_FILE.write_text(json.dumps(
                {"checked": sorted(self.checked)}, indent=1))
        except Exception as e:
            print(f"Could not save selection: {e}")

    def close(self):
        self.save_selection()
        self.win.quit()
        self.win.destroy()

    # --- the tree ---
    def shown(self):
        words = self.filter.get().lower().split()
        return [r for r in self.rels if matches(r, words)]

    def rebuild(self):
        """Fill the tree with the takes that match the filter."""
        self.tree.delete(*self.tree.get_children())
        self.items = {}
        filtering = bool(self.filter.get().strip())
        for rel in self.shown():
            parent = ""
            for k in range(len(rel.parts) - 1):         # make the folder nodes on the way down
                fid = "D:" + "/".join(rel.parts[:k + 1])
                if not self.tree.exists(fid):
                    self.tree.insert(parent, "end", iid=fid, text=rel.parts[k], open=filtering)
                parent = fid
            tid = "T:" + rel.as_posix()
            self.tree.insert(parent, "end", iid=tid, text=rel.stem.replace("Take ", ""))
            self.items[tid] = rel
        # open the folders that hold ticked takes, so you can see them
        for tid, rel in self.items.items():
            if rel.as_posix() in self.checked:
                p = self.tree.parent(tid)
                while p:
                    self.tree.item(p, open=True)
                    p = self.tree.parent(p)
        self.refresh()

    def takes_below(self, iid):
        """All take items at or below a tree item."""
        if iid in self.items:
            return [iid]
        out = []
        for child in self.tree.get_children(iid):
            out += self.takes_below(child)
        return out

    def refresh(self, iid=""):
        """Update the tick boxes (and the counts on the folders)."""
        for child in self.tree.get_children(iid):
            if child in self.items:
                box = BOX_ON if self.items[child].as_posix() in self.checked else BOX_OFF
                name = self.items[child].stem.replace("Take ", "")
                self.tree.item(child, text=f"{box} {name}")
            else:
                takes = self.takes_below(child)
                n_on = sum(self.items[t].as_posix() in self.checked for t in takes)
                box = BOX_ON if n_on == len(takes) else BOX_OFF if n_on == 0 else BOX_SOME
                name = child.split("/")[-1].removeprefix("D:")
                self.tree.item(child, text=f"{box} {name}   ({n_on}/{len(takes)})")
                self.refresh(child)
        if iid == "":
            n_shown = len(self.items)
            self.count.config(text=f"{len(self.checked)} ticked   |   {n_shown} of {len(self.rels)} takes shown")

    def on_click(self, event):
        iid = self.tree.identify_row(event.y)
        if not iid or "indicator" in self.tree.identify_element(event.x, event.y):
            return                                      # let the arrow open/close the folder
        takes = self.takes_below(iid)
        keys = [self.items[t].as_posix() for t in takes]
        if all(k in self.checked for k in keys):        # all ticked -> untick them
            self.checked.difference_update(keys)
        else:                                           # otherwise -> tick them all
            self.checked.update(keys)
        self.refresh()
        return "break"

    def set_shown(self, on):
        keys = [r.as_posix() for r in self.items.values()]
        if on:
            self.checked.update(keys)
        else:
            self.checked.difference_update(keys)
        self.refresh()

    def untick_all(self):
        self.checked.clear()
        self.refresh()

    # --- plotting ---
    def set_status(self, text):
        self.status.config(text=text)
        self.win.update_idletasks()

    def plot(self):
        rels = [r for r in self.rels if r.as_posix() in self.checked]
        self.win.config(cursor="watch")
        self.win.update_idletasks()
        try:
            summary = draw(self.fig, self.root, rels, status=self.set_status)
        except Exception as e:                          # e.g. a body name that doesn't exist
            print(f"Plot failed: {e}")
            summary = f"Plot failed: {e}"
        self.canvas.draw()
        self.set_status(summary)
        self.win.config(cursor="")
        self.save_selection()


# --- main --------------------------------------------------------------------
if __name__ == "__main__":
    rels = find_takes(ROOT)
    print(f"Found {len(rels)} take(s) under {ROOT}")
    Picker(ROOT, rels)
    tk.mainloop()

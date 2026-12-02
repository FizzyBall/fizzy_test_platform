"""
Paper figure: inner-ring pitch (q2) or outer-ring yaw (q1) during a small, slow sinusoid
(27-10) next to the large sinusoid of 09-10. Three runs of each test are overlaid, one
colour per run. Both panels show the same time span, in degrees, with a secondary axis
that counts full revolutions. Pick the joint with JOINT in the settings.

Pitch = InnerRing relative to OuterRing, yaw = OuterRing relative to Frame: the rotation
about the joint axis. That axis is found from the data (the joint is 1-DOF), so the
angle does not depend on how the OptiTrack rigid bodies happen to be oriented
(the old "rotZ" Euler angle did).

Sized for a double-column paper (full text width). Change the SETTINGS and press Run.
Saves sine_compare_<joint>.pdf (for LaTeX) and .png next to this script.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from optitrack_io import load_take
import plot_style as ps
import paths


# =============================================================================
# SETTINGS
# =============================================================================
ROOT = paths.OPTITRACK

# One panel per test.
#   folder - below ROOT; every Take*.csv in it is one run
#   takes  - which runs (part of the file name is enough); None -> the first N_RUNS
#   cut    - s; ignore the start of each recording (handling before the test)
#   t_max  - s shown after the onset (same for both panels, so the time axes match)
#   t_stop - s; when the input stops (ACTUATION_S in the IMU log header). A dotted line is
#            drawn there if it falls inside the plot. None -> no line.
# Both panels are in degrees; a panel that turns over gets ticks and dashed lines every 360 deg.
T_MAX = 12.5
PANELS = [
    dict(title=r"Large sinusoid, $A = 1$, $f = 1$ Hz",
         folder="09_10/Sinusoid/A_1_f1_30cycles", takes=None, cut=10, t_max=T_MAX, t_stop=30.0),
    dict(title=r"Small sinusoid, $A = 0.5$, $f = 0.4$ Hz",
         folder="27_10/balanced/smallsine_slow", takes=None, cut=10, t_max=T_MAX, t_stop=12.5),
]
N_RUNS = 3

# Which joint to plot: "pitch" (q2) or "yaw" (q1). Everything else follows from JOINTS.
JOINT = "pitch"

# Per joint:
#   parent, child - the angle is the child body relative to the parent body
#   ref_axis      - approximate hinge axis, written in the PARENT rigid-body frame of Motive.
#                   The fitted axis is flipped to point along it (fixes the sign).
#   sign          - +1 or -1, extra sign so the positive angle matches the model's frames
#   label         - y-axis label
# Pitch: the fitted axis lies close to the Motive z-axis of the OuterRing body (~15 deg off).
# Yaw:   the Frame axis is a guess (Motive is y-up). CHECK the sign of both once: turn the
#        ring by hand in the positive direction of your model and see if the plot goes up.
JOINTS = {
    "pitch": dict(parent="OuterRing", child="InnerRing", ref_axis=[0, 0, 1], sign=+1,
                  label=r"inner-ring pitch $\theta$"),
    "yaw":   dict(parent="Frame", child="OuterRing", ref_axis=[0, 1, 0], sign=+1,
                  label=r"outer-ring yaw $q_1$"),
}

# t = 0 is always taken from the PITCH (the inner ring is what the motor drives), so the
# pitch and yaw figures share the same time axis.
THRESHOLD = 2                # deg; t = 0 where the inner ring has pitched more than this
T_BEFORE  = 1                # s shown before t = 0

# Which panel the joint axes are fitted on (index in PANELS). Small movements give a noisy
# axis, so fit it on the large movements and use that same axis for every panel.
# None -> every panel fits its own axis.
AXIS_PANEL = 0               # the large sinusoid

WIDTH  = 7.0                 # inch; double column / full text width (~17.8 cm)
HEIGHT = 2.5                 # inch
FONT   = ps.FONT             # pt; axis labels, titles and legend (same as the other figures)
FONT_FAMILY = "sans-serif"   # "serif" to match a LaTeX body font
OUT = paths.FIGURES / f"sine_compare_{JOINT}"
# =============================================================================

J = JOINTS[JOINT]


COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]          # same colours as the other scripts

# Plots constant in all graphs: font, line widths, tick direction, no top/right spines, embedded fonts for LaTeX.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT, "legend.fontsize": FONT,
    "xtick.labelsize": ps.SMALL, "ytick.labelsize": ps.SMALL,
    "axes.spines.top": True, "axes.spines.right": True,     # plot_style turns these off
    "axes.linewidth": 0.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,     # embedded fonts, as IEEE requires
})


def rotation(rb, body):
    """All quaternions of one body as a scipy Rotation."""
    return R.from_quat(rb[[f"{body}_qx", f"{body}_qy", f"{body}_qz", f"{body}_qw"]].to_numpy())


def joint_rotation(rb, j):
    """Child body in the parent-body frame, relative to the first frame (starts at 0)."""
    rel = rotation(rb, j["parent"]).inv() * rotation(rb, j["child"])
    return rel * rel[0].inv()


def joint_axis(rotations, j):
    """Hinge axis: main direction of all rotation vectors of all runs together
    (same as the first right singular vector in the paper). Flipped to point along
    ref_axis, so every run and every test uses the same direction."""
    rv = np.vstack([r.as_rotvec() for r in rotations])
    axis = np.linalg.eigh(rv.T @ rv)[1][:, -1]
    return axis if axis @ j["ref_axis"] >= 0 else -axis


def angle_about(rot, axis):
    """Signed angle [deg] about a fixed axis, unwrapped (so full turns keep counting)."""
    q = rot.as_quat()                                   # x, y, z, w
    return np.degrees(np.unwrap(2 * np.arctan2(q[:, :3] @ axis, q[:, 3])))


def fit_axis(rbs, j):
    """Joint axis fitted on all runs of one panel together."""
    return joint_axis([joint_rotation(rb, j) for rb in rbs], j)


def joint_angles(rbs, j, axis):
    """Angle [deg] of one joint for every run (q1 or q2, eq. (22) in the paper)."""
    return [j["sign"] * angle_about(joint_rotation(rb, j), axis) for rb in rbs]


def load_rbs(p):
    """Rigid-body data of the runs of one panel, with the start cut off."""
    paths = sorted((ROOT / p["folder"]).glob("Take*.csv"))
    if p["takes"] is not None:
        paths = [f for f in paths if any(s in f.name for s in p["takes"])]
    else:
        paths = paths[:N_RUNS]

    rbs = []
    for f in paths:
        rb = load_take(f)[1]
        rbs.append(rb[rb["time"] >= p["cut"]].reset_index(drop=True))
    return paths, rbs


def load_panel(paths, rbs, axes):
    pitches = joint_angles(rbs, JOINTS["pitch"], axes["pitch"])   # only used to find t = 0
    thetas = joint_angles(rbs, J, axes[JOINT])                    # the joint that is plotted

    runs = []
    for f, rb, pitch, theta in zip(paths, rbs, pitches, thetas):
        i0 = int(np.argmax(np.abs(pitch) > THRESHOLD))
        t = rb["time"].to_numpy() - rb["time"].iloc[i0]
        rest = (t >= -0.5) & (t <= -0.1)
        theta = theta - np.mean(theta[rest])            # 0 = rest level just before the onset
        print(f"{f.name}: t = 0 at {rb['time'].iloc[i0]:.2f} s, {JOINT} range "
              f"{theta.min():.1f} .. {theta.max():.1f} deg")
        runs.append((t, theta))
    return runs


loaded = [load_rbs(p) for p in PANELS]

# Axes per panel: each panel's own fit, or the fit of AXIS_PANEL for all of them.
own_axes = [{name: fit_axis(rbs, JOINTS[name]) for name in ("pitch", JOINT)}
            for _, rbs in loaded]
print("\nFitted axes (in the parent rigid-body frame):")
for p, axes in zip(PANELS, own_axes):
    for name, a in axes.items():
        print(f"  {p['folder']:40s} {name:5s} [{a[0]:+.3f} {a[1]:+.3f} {a[2]:+.3f}]")
if AXIS_PANEL is not None:
    shared = own_axes[AXIS_PANEL]
    print(f"Using the axes of {PANELS[AXIS_PANEL]['folder']} for all panels. Angle to own fit:")
    for p, axes in zip(PANELS, own_axes):
        for name in axes:
            off = np.degrees(np.arccos(np.clip(axes[name] @ shared[name], -1, 1)))
            print(f"  {p['folder']:40s} {name:5s} {off:5.1f} deg")
    own_axes = [shared] * len(PANELS)
print()

data = [load_panel(paths, rbs, axes) for (paths, rbs), axes in zip(loaded, own_axes)]


# --- figure ---------------------------------------------------------------------
# plt.rcParams.update({"font.size": FONT, "font.family": FONT_FAMILY,
#                      "axes.labelsize": FONT, "axes.titlesize": FONT,
#                      "xtick.labelsize": FONT - 1, "ytick.labelsize": FONT - 1,
#                      "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
#                      "xtick.major.size": 2.5, "ytick.major.size": 2.5,
#                      "axes.spines.top": False, "axes.spines.right": False,
#                      "pdf.fonttype": 42})

fig, axs = plt.subplots(1, len(PANELS), figsize=(WIDTH, HEIGHT))

for i, (ax, p, runs) in enumerate(zip(axs, PANELS, data)):
    for k, (t, theta) in enumerate(runs):
        show = (t >= -T_BEFORE) & (t <= p["t_max"])
        ax.plot(t[show], theta[show], color=COLORS[k % len(COLORS)], lw=0.8,
                label=f"run {k + 1}")
    ax.axhline(0, color="#9a9a9a", lw=0.5, zorder=0)
    ax.grid(alpha=0.25, lw=0.5)
    ax.set_xlim(-T_BEFORE, p["t_max"])
    ax.xaxis.set_major_locator(plt.MaxNLocator(8, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
    ax.set_xlabel("time since onset [s]")
    ax.set_ylabel(rf"{J['label']} [deg]", labelpad=5)
    ax.set_title(rf"$\bf{{({'ab'[i]})}}$ {p['title']}", loc="left", pad=4)

    # Input stops: dotted vertical line (only if it falls inside the plot).
    if p["t_stop"] is not None and p["t_stop"] < p["t_max"]:
        ax.axvline(p["t_stop"], color="k", lw=0.8, ls=":", zorder=1)
        ax.text(p["t_stop"], 0.97, "input stops ", transform=ax.get_xaxis_transform(),
                ha="right", va="top", fontsize=ps.SMALL,
                bbox=dict(fc="white", ec="none", pad=0.5))

    # Revolutions: when the ring turns over, put the ticks every 360 deg and draw a
    # grey dashed line on each, so one dashed line = one revolution.
    lo, hi = ax.get_ylim()
    revs = np.arange(np.ceil(lo / 360), np.floor(hi / 360) + 1).astype(int)
    if len(revs) > 1:
        ax.set_yticks(360 * revs)
        ax.set_ylim(lo, hi)
        ax.grid(False, axis="y")                        # the dashed lines replace the grid
        for n in revs:
            if n != 0:                                  # 0 already has the solid line
                ax.axhline(360 * n, color="#9a9a9a", lw=0.6, ls="--", zorder=0)

fig.tight_layout(pad=0.3, w_pad=1.0)

# One legend for both panels, in a thin box centred in the gap between the two x-labels
# (measured after the layout, so it stays centred when the tick labels change width).
fig.canvas.draw()
to_fig = fig.transFigure.inverted()
left_end = to_fig.transform(axs[0].xaxis.label.get_window_extent())[1, 0]
right_start = to_fig.transform(axs[1].xaxis.label.get_window_extent())[0, 0]
handles, labels = axs[0].get_legend_handles_labels()
leg = fig.legend(handles, labels, loc="lower center",
                 bbox_to_anchor=((left_end + right_start) / 2, 0.012),
                 ncol=len(labels), frameon=True, fancybox=False, edgecolor="#9a9a9a",
                 fontsize=ps.SMALL, borderpad=0.25, borderaxespad=0, handlelength=1.0,
                 handletextpad=0.4, columnspacing=0.8)
leg.get_frame().set_linewidth(0.5)
for line in leg.get_lines():
    line.set_linewidth(1.5)                             # thicker than the data, easier to see

fig.savefig(OUT.with_suffix(".pdf"))
fig.savefig(OUT.with_suffix(".png"), dpi=300)
print(f"\nSaved {OUT.with_suffix('.pdf')} and .png")
plt.show()

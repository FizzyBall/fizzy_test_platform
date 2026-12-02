"""
One style for all paper figures. Change something here and re-run a plot script to apply it.

Use in a plot script:

    import plot_style as ps

    fig, ax = plt.subplots(figsize=(ps.WIDTH, 2.0))
    ax.plot(t, measured, **ps.MEASURED, label="Measured")
    ax.plot(t, model,    **ps.MODEL,    label="Model")
"""
import matplotlib.pyplot as plt

# --- sizes ----------------------------------------------------------------------
WIDTH = 3.4             # inch; one column of a two-column paper
FONT  = 11              # pt; axis labels and legend
SMALL = FONT - 1        # pt; tick labels and notes in the plot

# --- lines (colour, width, dash pattern) ----------------------------------------
MEASURED = dict(color="#F5A65B", lw=1.7)                          # thick light orange, at the back
MODEL    = dict(color="k",       lw=0.8, ls=(0, (4, 1.5)))        # thin black dashed, on top
MODEL2   = dict(color="#0072B2", lw=1.2, ls=(0, (1, 1.2)))        # blue dotted, if there is a second model

# --- small things ---------------------------------------------------------------
GRID   = dict(alpha=0.25, lw=0.5)
LEGEND = dict(frameon=False, handlelength=1.8, handletextpad=0.5, columnspacing=1.2, borderaxespad=0.1)

# applied as soon as this file is imported
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": FONT,
    "axes.labelsize": FONT,
    "legend.fontsize": FONT,
    "xtick.labelsize": SMALL,
    "ytick.labelsize": SMALL,
    "axes.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "pdf.fonttype": 42,     # embedded fonts, as IEEE requires
})

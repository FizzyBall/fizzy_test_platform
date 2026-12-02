"""
Frequency analysis of the OptiTrack takes: in which frequency range is the motion, and what
low-pass cutoff (CUTOFF_HZ in kinematics.py) removes the noise without touching the motion?

Press Run. The same window as plot_takes_picker.py opens: tick takes, press "Plot" (or Enter).
The results of the ticked takes are averaged. Numbers are printed in the terminal as well.

The 4 panels:
  1. Power spectrum (PSD) of the signal. The motion is the big hump at low frequency, the marker noise
     is the flat floor at high frequency. A good cutoff lies where the hump has sunk into the floor.
  2. Cumulative power: which fraction of the signal's power lies below a frequency.
     f95 / f99 = the frequency below which 95 % / 99 % of the power lies.
  3. The same spectrum after differentiating twice (acceleration). Differentiating multiplies the
     spectrum by (2*pi*f)^4, so the noise floor turns into a steep rising line. Everything right of the
     crossing is noise; that's why the filter is needed before differentiating.
  4. Residual analysis (Winter, "Biomechanics and Motor Control of Human Movement", ch. 3):
     RMS difference between the raw and the filtered signal, for many cutoffs. At high cutoffs only noise
     is removed and the curve is a straight line; extending that line to 0 Hz gives the noise level.
     The cutoff where the curve meets that level removes about as much as there is noise.

Two cutoff suggestions come out:
  f_snr    - the highest frequency where the signal is still SNR_FACTOR x above the noise floor.
  f_winter - from the residual analysis.
Pick something around these, and check it on the time plots (kinematics.py __main__ / plot_amag_picker.py).
"""
import json
try:
    import tkinter as tk
    from tkinter import ttk, filedialog
except ImportError:   # no tkinter: the analysis functions still work, only the interactive window does not
    tk = ttk = filedialog = None
from pathlib import Path
import numpy as np
from scipy.signal import welch, butter, filtfilt

# The window (file list, tick boxes, filter) is reused from plot_takes_picker.py.
import plot_takes_picker as ptp
import optitrack_io
import optitrack_io_positions
import paths
import plot_style as ps


# =============================================================================
# SETTINGS
# =============================================================================

# 1. Where the takes are -------------------------------------------------------
ROOT = str(paths.OPTITRACK)

# 2. Which signal ----------------------------------------------------------------
#   "position" - rigid-body position [mm] (what kinematics.py filters and differentiates)
#   "angle"    - rotation angle [deg] of BODY relative to RELATIVE_TO (like plot_takes_picker.py)
SIGNAL = "position"
BODY   = "Pendulum"       # position bodies: "Origin", "Base", "InnerRing", "OuterRing", "Pendulum"
                          # angle bodies:    "Frame", "OuterRing", "InnerRing", "Pendulum"
COMPS  = "xyz"            # position only: axes to use; the spectra of the axes are added up
RELATIVE_TO = "Frame"     # angle only
AXIS = "Y"                # angle only: "X", "Y" or "Z"
SEQ  = "YXZ"              # angle only: Euler sequence

# 3. Time window, in seconds of the recording's own time -------------------------
CUT_START = 10
CUT_END   = None          # None -> up to the end

# 4. Analysis --------------------------------------------------------------------
SEGMENT    = 8            # s; Welch segment length. Longer -> finer frequency steps (1/SEGMENT Hz), more noisy PSD
NOISE_BAND = (30, None)   # Hz; band that holds only noise, used for the noise floor. None -> up to Nyquist
SNR_FACTOR = 10           # f_snr = highest frequency where the PSD is still this many times above the noise floor
ORDER      = 4            # Butterworth order for the residual analysis (same as kinematics.py)
WINTER_FIT = (20, 40)     # Hz; cutoffs where the residual curve is a straight line (only noise is removed)
CHOSEN_CUTOFF = 10        # Hz; the cutoff you use, drawn as a gray line (kinematics.py uses 6, plot_amag_picker.py 10)

# 5. Export for the paper ("Export figure" button) ----------------------------------
# Saves the chosen panels as a PDF (+ PNG) for a double-column paper, in the same style as
# plot_sine_compare.py (STIX serif font, sizes from plot_style.py, ticks inside, boxed axes).
#   "column" - 3.5 in wide, fits one column; two panels are stacked
#   "page"   - 7.0 in wide, spans both columns (figure* in LaTeX); two panels side by side
EXPORT_LAYOUT = "column"
# Which panels go in the exported figure, in this order (1 or 2 of them):
#   "psd"        - power spectrum
#   "cumulative" - cumulative power, with the 99 % and 99.9 % limits
#   "residual"   - Winter residual analysis
# e.g. ["psd", "cumulative"], ["psd", "residual"], ["psd"]
EXPORT_PANELS = ["psd", "cumulative"]
EXPORT_DIR    = str(paths.FIGURES)
EXPORT_FMAX   = None      # Hz; frequency axis of the exported panels ends here (only the view: the noise
                          # floor and the residual fit still use the full range). None -> up to Nyquist

# =============================================================================


SELECTION_FILE = Path(__file__).with_name("frequency_analysis_selection.json")
UNIT = {"position": "mm", "angle": "deg"}[SIGNAL]


# --- loading ----------------------------------------------------------------------

_cache = {}                                              # path -> (time, signals), so each take is read only once


def load_signals(path):
    """Time [s] and a list of 1-D signals (one per axis) of the full take."""
    if path not in _cache:
        if SIGNAL == "position":
            rb = optitrack_io_positions.load_take(path)[1]
            cols = [f"{BODY}_{c}" for c in COMPS]
            missing = [c for c in cols if c not in rb]
            if missing:
                raise KeyError(f"{missing} not found. Bodies in this take: "
                               f"{sorted({c[:-2] for c in rb.columns if c.endswith('_x')})}")
            signals = [rb[c].to_numpy() for c in cols]
        else:
            rb = optitrack_io.load_take(path)[1]
            signals = [ptp.relative_angle(rb, BODY, RELATIVE_TO, AXIS, SEQ, unwrap=True)]
        _cache[path] = (rb["time"].to_numpy(), signals)
    return _cache[path]


# --- the analysis -----------------------------------------------------------------

def spectrum(signals, fs):
    """Welch PSD, summed over the axes. Returns f [Hz], psd [unit²/Hz]."""
    nper = min(len(signals[0]), int(SEGMENT * fs))
    psd = 0
    for x in signals:
        # detrend="linear" removes a slow drift / offset, so it doesn't swamp the lowest frequencies
        f, p = welch(x, fs=fs, nperseg=nper, detrend="linear")
        psd = psd + p
    return f, psd


def residuals(time, signals, keep, fs, cutoffs):
    """Winter residual: RMS of (raw - filtered) over the kept samples, for every cutoff.
    Filtering is done on the full take (no edge effects inside the window), like plot_amag_picker.py."""
    res = []
    for fc in cutoffs:
        b, a = butter(ORDER, fc / (fs / 2))
        sq = sum((x[keep] - filtfilt(b, a, x)[keep]) ** 2 for x in signals)   # summed over the axes
        res.append(np.sqrt(np.mean(sq)))
    return np.array(res)


def analyse(time, signals):
    """All numbers for one take."""
    fs = 1 / np.median(np.diff(time))
    keep = time >= CUT_START
    if CUT_END is not None:
        keep &= time <= CUT_END
    if keep.sum() < 2 * fs:
        raise ValueError(f"less than 2 s left after cutting to {CUT_START}-{CUT_END} s")

    f, psd = spectrum([x[keep] for x in signals], fs)
    cutoffs = np.arange(0.5, 0.9 * fs / 2, 0.5)
    res = residuals(time, signals, keep, fs, cutoffs)
    return dict(fs=fs, f=f, psd=psd, cutoffs=cutoffs, res=res)


def summarise(f, psd, cutoffs, res, fs):
    """Peak, power fractions, noise floor and the two cutoff suggestions, from the (averaged) curves."""
    hi = NOISE_BAND[1] if NOISE_BAND[1] is not None else fs / 2
    in_noise = (f >= NOISE_BAND[0]) & (f <= hi)
    floor = np.median(psd[in_noise])                     # median: a single spike in the band doesn't count

    # cumulative power, without the 0 Hz bin (that's just the offset, mostly removed by the detrend)
    p = psd.copy()
    p[0] = 0
    cum = np.cumsum(p) / np.sum(p)
    f_at = lambda frac: f[np.argmax(cum >= frac)]

    i_peak = np.argmax(p)

    # f_snr: highest frequency below the noise band where the PSD is still SNR_FACTOR x above the floor
    above = np.where((psd > SNR_FACTOR * floor) & (f < NOISE_BAND[0]))[0]
    f_snr = f[above[-1]] if len(above) else np.nan

    # Winter: straight line through the residuals in WINTER_FIT, its value at 0 Hz = noise RMS.
    fit = (cutoffs >= WINTER_FIT[0]) & (cutoffs <= WINTER_FIT[1])
    slope, intercept = np.polyfit(cutoffs[fit], res[fit], 1)
    below = np.where(res <= intercept)[0]
    f_winter = cutoffs[below[0]] if len(below) else np.nan

    return dict(cum=cum, floor=floor, f_peak=f[i_peak], f90=f_at(0.90), f95=f_at(0.95), f99=f_at(0.99),
                f999=f_at(0.999), f_snr=f_snr, slope=slope, intercept=intercept, f_winter=f_winter)


# --- plotting -----------------------------------------------------------------------

def draw(fig, root, rels, status=print):
    """Analyse the ticked takes, draw the 4 panels into fig. Returns a short summary."""
    fig.clear()
    if not rels:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Tick one or more takes and press Plot", ha="center", va="center",
                color="gray", transform=ax.transAxes)
        ax.set_axis_off()
        return "nothing ticked"

    labels, common = ptp.short_labels(rels)
    results, names, skipped = [], [], []
    for i, (rel, take) in enumerate(zip(rels, labels)):
        status(f"Analysing {i + 1}/{len(rels)}: {rel.name}")
        try:
            results.append(analyse(*load_signals(Path(root) / rel)))
            names.append(take)
        except Exception as e:
            print(f"{rel}: skipped ({e})")
            skipped.append(rel.name)
    if not results:
        return f"nothing could be analysed, skipped {len(skipped)} (see terminal)"

    # average over the takes, on the grid of the first take (all takes normally have the same fs and segment)
    fs = results[0]["fs"]
    f, cutoffs = results[0]["f"], results[0]["cutoffs"]
    psd = np.mean([np.interp(f, r["f"], r["psd"]) for r in results], axis=0)
    res = np.mean([np.interp(cutoffs, r["cutoffs"], r["res"]) for r in results], axis=0)
    s = summarise(f, psd, cutoffs, res, fs)
    _last.clear()                                        # remembered for the "Export figure" button
    _last.update(results=results, f=f, psd=psd, cutoffs=cutoffs, res=res, s=s, fs=fs, common=common)

    # --- terminal table ---
    print(f"\n{BODY} {SIGNAL}" + (f" {COMPS}" if SIGNAL == "position" else f" rot{AXIS} rel. {RELATIVE_TO}")
          + f", {CUT_START}-{CUT_END} s, fs = {fs:.0f} Hz")
    print(f"{'take':40s} {'peak':>6s} {'f95':>6s} {'f99':>6s} {'f_snr':>6s} {'f_winter':>8s}   [Hz]")
    for name, r in zip(names, results):
        t = summarise(r["f"], r["psd"], r["cutoffs"], r["res"], r["fs"])
        print(f"{name[:40]:40s} {t['f_peak']:6.2f} {t['f95']:6.2f} {t['f99']:6.2f} {t['f_snr']:6.1f} {t['f_winter']:8.1f}")
    print(f"{'AVERAGE':40s} {s['f_peak']:6.2f} {s['f95']:6.2f} {s['f99']:6.2f} {s['f_snr']:6.1f} {s['f_winter']:8.1f}")
    print(f"99.9 % of the power below {s['f999']:.2f} Hz; noise RMS (Winter) = {s['intercept']:.3g} {UNIT}\n")

    blue, orange, green, yellow, pink = ptp.COLORS[:5]
    axs = fig.subplots(2, 2)
    (a_psd, a_cum), (a_acc, a_res) = axs
    nz = f > 0                                           # log axes can't show 0 Hz

    def mark(ax, label=True):
        """Vertical lines for the two suggestions and the current cutoff."""
        ax.axvline(s["f_snr"], color=orange, lw=1.2, ls="--", label=f"f_snr = {s['f_snr']:.1f} Hz" if label else None)
        ax.axvline(s["f_winter"], color=green, lw=1.2, ls="--", label=f"f_winter = {s['f_winter']:.1f} Hz" if label else None)
        ax.axvline(CHOSEN_CUTOFF, color="gray", lw=1, ls=":", label=f"chosen {CHOSEN_CUTOFF} Hz" if label else None)

    # 1. PSD
    if len(results) > 1:
        for r in results:
            a_psd.loglog(r["f"][r["f"] > 0], r["psd"][r["f"] > 0], color=blue, lw=0.5, alpha=0.25)
    a_psd.loglog(f[nz], psd[nz], color=blue, lw=1.4, label="PSD" + (" (mean)" if len(results) > 1 else ""))
    a_psd.axhline(s["floor"], color=pink, lw=1.2, label="noise floor")
    a_psd.axhline(SNR_FACTOR * s["floor"], color=pink, lw=1, ls=":", label=f"{SNR_FACTOR} x noise floor")
    a_psd.axvspan(NOISE_BAND[0], NOISE_BAND[1] or fs / 2, color=pink, alpha=0.08)
    mark(a_psd)
    a_psd.set_ylabel(f"PSD [{UNIT}²/Hz]")
    a_psd.set_title(f"1. spectrum, peak at {s['f_peak']:.2f} Hz", loc="left", fontsize=10)
    a_psd.legend(frameon=False, fontsize=7)

    # 2. cumulative power
    a_cum.semilogx(f[nz], 100 * s["cum"][nz], color=blue, lw=1.4)
    for frac, key, col in [(95, "f95", yellow), (99, "f99", orange)]:
        a_cum.axhline(frac, color=col, lw=0.8, ls=":")
        a_cum.plot(s[key], frac, "o", color=col, label=f"{frac} % below {s[key]:.2f} Hz")
    mark(a_cum, label=False)
    a_cum.set_ylim(0, 102)
    a_cum.set_ylabel("cumulative power [%]")
    a_cum.set_title("2. where the power is", loc="left", fontsize=10)
    a_cum.legend(frameon=False, fontsize=7, loc="lower right")

    # 3. acceleration spectrum: PSD * (2 pi f)^4
    w4 = (2 * np.pi * f[nz]) ** 4
    a_acc.loglog(f[nz], psd[nz] * w4, color=blue, lw=1.4, label="spectrum of the 2nd derivative")
    a_acc.loglog(f[nz], s["floor"] * w4, color=pink, lw=1.2, label="noise floor x (2πf)⁴")
    mark(a_acc, label=False)
    a_acc.set_xlabel("frequency [Hz]")
    a_acc.set_ylabel(f"PSD [({UNIT}/s²)²/Hz]")
    a_acc.set_title("3. after differentiating twice", loc="left", fontsize=10)
    a_acc.legend(frameon=False, fontsize=7)

    # 4. Winter residual analysis
    a_res.plot(cutoffs, res, color=blue, lw=1.4, label="RMS(raw - filtered)")
    a_res.plot(cutoffs, s["intercept"] + s["slope"] * cutoffs, color=pink, lw=1, ls="--",
               label=f"line fitted in {WINTER_FIT[0]}-{WINTER_FIT[1]} Hz")
    a_res.axhline(s["intercept"], color=pink, lw=1, ls=":", label=f"noise RMS = {s['intercept']:.3g} {UNIT}")
    mark(a_res, label=False)
    a_res.set_ylim(0, 4 * max(s["intercept"], res[-1]))
    a_res.set_xlabel("cutoff frequency [Hz]")
    a_res.set_ylabel(f"residual [{UNIT}]")
    a_res.set_title("4. residual analysis (Winter)", loc="left", fontsize=10)
    a_res.legend(frameon=False, fontsize=7)

    for ax in axs.flat:
        ax.grid(alpha=0.3, which="both")
    what = f"{BODY} {SIGNAL} {COMPS}" if SIGNAL == "position" else f"{BODY} rot{AXIS} rel. {RELATIVE_TO}"
    where = f"   ({common})" if common else ""
    fig.suptitle(f"{what}, {len(results)} take(s), {CUT_START}-{CUT_END or 'end'} s{where}", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()

    summary = (f"{len(results)} take(s): peak {s['f_peak']:.2f} Hz, 99 % below {s['f99']:.2f} Hz, "
               f"f_snr {s['f_snr']:.1f} Hz, f_winter {s['f_winter']:.1f} Hz")
    if skipped:
        summary += f"; skipped {len(skipped)} (see terminal)"
    return summary


# --- export for the paper ---------------------------------------------------------

_last = {}                                               # results of the last Plot, filled by draw()

# Same look as plot_sine_compare.py: font, line widths, ticks inside, all four spines, embedded fonts.
PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": ps.FONT, "axes.labelsize": ps.FONT, "axes.titlesize": ps.FONT, "legend.fontsize": ps.SMALL,
    "xtick.labelsize": ps.SMALL, "ytick.labelsize": ps.SMALL,
    "axes.spines.top": True, "axes.spines.right": True,
    "axes.linewidth": 0.5,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False,            # ticks only on the left and bottom
    "lines.linewidth": 0.8,
    "pdf.fonttype": 42,                                  # embedded fonts, as IEEE requires
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}

# Colours as in plot_sine_compare.py
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
GRAY = "#9a9a9a"

# Legend: thin grey box, white inside so lines pass behind it (like plot_sine_compare.py)
PAPER_LEGEND = dict(frameon=True, fancybox=False, edgecolor=GRAY, facecolor="white", framealpha=1,
                    borderpad=0.25, borderaxespad=0.3, handlelength=1.0, handletextpad=0.4,
                    labelspacing=0.15)


def paper_legend(ax, loc, anchor=None):
    """anchor: (x, y) in axes coordinates (0-1) where the loc corner of the legend goes; None -> the corner."""
    leg = ax.legend(loc=loc, bbox_to_anchor=anchor, **PAPER_LEGEND)
    leg.get_frame().set_linewidth(0.5)


def f_max(fs):
    """Right end of the frequency axis of the exported panels."""
    return fs / 2 if EXPORT_FMAX is None else min(EXPORT_FMAX, fs / 2)


def paper_title(ax, letter, title):
    """Bold (a)/(b) followed by the title, left-aligned, as in plot_sine_compare.py."""
    ax.set_title((rf"$\bf{{({letter})}}$ " if letter else "") + title, loc="left", pad=4)


def draw_paper(fig):
    """The panels in EXPORT_PANELS of the last Plot, styled for a paper."""
    panels = {"psd": (draw_paper_psd, "Power spectrum"),
              "cumulative": (draw_paper_cumulative, "Cumulative power"),
              "residual": (draw_paper_residual, "Residual analysis")}
    unknown = [p for p in EXPORT_PANELS if p not in panels]
    if unknown or not 1 <= len(EXPORT_PANELS) <= 2:
        raise ValueError(f"EXPORT_PANELS = {EXPORT_PANELS}: use 1 or 2 of {list(panels)}")

    n = len(EXPORT_PANELS)
    if n == 1:
        axes = [fig.subplots()]
    elif EXPORT_LAYOUT == "column":
        axes = fig.subplots(2, 1)                        # stacked
    else:
        axes = fig.subplots(1, 2)                        # side by side

    for i, (name, ax) in enumerate(zip(EXPORT_PANELS, axes)):
        draw_panel, title = panels[name]
        letter = "ab"[i] if n > 1 else None              # (a), (b) when there are two panels
        draw_panel(ax, _last)
        paper_title(ax, letter, title)
        ax.grid(alpha=0.25, lw=0.5, which="major")
    fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=1.0)


def draw_paper_psd(a_psd, d):
    """The power spectrum panel of the paper figure."""
    f, psd, s, fs = d["f"], d["psd"], d["s"], d["fs"]
    nz = f > 0

    # single takes faded, mean on top
    if len(d["results"]) > 1:
        for r in d["results"]:
            a_psd.loglog(r["f"][r["f"] > 0], r["psd"][r["f"] > 0], color=BLUE, lw=0.4, alpha=0.25)
    a_psd.loglog(f[nz], psd[nz], color=BLUE)              # no legend entry: the y-label says it's the PSD
    a_psd.axhline(s["floor"], color=ORANGE, lw=0.8, label="noise floor")
    a_psd.axvspan(NOISE_BAND[0], NOISE_BAND[1] or fs / 2, color=ORANGE, alpha=0.08, lw=0)
    a_psd.axvline(CHOSEN_CUTOFF, color="k", lw=0.8, ls="--", label=f"cutoff {CHOSEN_CUTOFF:g} Hz")
    a_psd.set_xlim(f[nz][0], f_max(fs))
    a_psd.set_xlabel("frequency [Hz]")
    a_psd.set_ylabel(f"PSD [{UNIT}$^2$/Hz]", labelpad=5)
    paper_legend(a_psd, "upper right")                   # empty corner: the spectrum has dropped there


def draw_paper_cumulative(a_cum, d):
    """The cumulative power panel of the paper figure: which % of the power lies below each frequency."""
    f, s, fs = d["f"], d["s"], d["fs"]
    nz = f > 0

    a_cum.semilogx(f[nz], 100 * s["cum"][nz], color=BLUE)  # no legend entry: the y-label says it
    # the 99 % and 99.9 % limits: a dot on the curve and a dotted line down to the frequency axis
    for frac, key, col in [(99, "f99", GREEN), (99.9, "f999", ORANGE)]:
        a_cum.plot(s[key], frac, "o", color=col, ms=3.5, zorder=3, label=f"{frac:g} %: {s[key]:.1f} Hz")
        a_cum.plot([s[key], s[key]], [0, frac], color=col, lw=0.8, ls=":")
    a_cum.axvline(CHOSEN_CUTOFF, color="k", lw=0.8, ls="--", label=f"cutoff {CHOSEN_CUTOFF:g} Hz")
    a_cum.set_xlim(f[nz][0], f_max(fs))                  # same frequency axis as the spectrum
    a_cum.set_ylim(0, 103)
    a_cum.yaxis.set_major_locator(plt_locator(6))
    a_cum.set_xlabel("frequency [Hz]")
    a_cum.set_ylabel("cumulative power [%]", labelpad=5)
    # below the plateau, right of the rise; lifted off the x-axis so you see where the vertical lines end
    paper_legend(a_cum, "lower right", anchor=(1, 0.12))


def draw_paper_residual(a_res, d):
    """The Winter residual analysis panel of the paper figure."""
    cutoffs, res, s = d["cutoffs"], d["res"], d["s"]

    a_res.plot(cutoffs, res, color=BLUE)                  # no legend entry: the y-label says it
    a_res.plot(cutoffs, s["intercept"] + s["slope"] * cutoffs, color=ORANGE, lw=0.8, ls="--",
               label=f"linear fit {WINTER_FIT[0]}–{WINTER_FIT[1]} Hz")
    a_res.axhline(s["intercept"], color=ORANGE, lw=0.8, ls=":", label=f"noise RMS {s['intercept']:.2f} {UNIT}")
    a_res.plot(s["f_winter"], s["intercept"], "o", color=GREEN, ms=3.5, zorder=3,
               label=f"$f_c$ = {s['f_winter']:.1f} Hz")
    a_res.axvline(CHOSEN_CUTOFF, color="k", lw=0.8, ls="--")
    a_res.set_xlim(0, f_max(d["fs"]) if EXPORT_FMAX is not None else cutoffs[-1])
    a_res.set_ylim(0, 4 * max(s["intercept"], res[-1]))
    a_res.xaxis.set_major_locator(plt_locator(8))
    a_res.set_xlabel("cutoff frequency [Hz]")
    a_res.set_ylabel(f"residual [{UNIT}]", labelpad=5)
    paper_legend(a_res, "upper right")


def plt_locator(n):
    """Round tick steps (1, 2, 5, 10), at most n ticks, as in plot_sine_compare.py."""
    from matplotlib.ticker import MaxNLocator
    return MaxNLocator(n, steps=[1, 2, 5, 10])


def export(path):
    """Save the paper figure of the last Plot as PDF and PNG (same name). Returns the PDF path."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    if not _last:
        raise RuntimeError("press Plot first")
    # figure size in inches: 3.5 = one column, 7.0 = full page width (same as plot_sine_compare.py)
    if len(EXPORT_PANELS) == 2:
        size = (3.5, 4.6) if EXPORT_LAYOUT == "column" else (7.0, 2.5)
    else:                                                # one panel
        size = (3.5, 2.5) if EXPORT_LAYOUT == "column" else (7.0, 2.5)
    with rc_context(PAPER_STYLE):
        fig = Figure(figsize=size)
        draw_paper(fig)
        path = Path(path).with_suffix(".pdf")
        fig.savefig(path)
        fig.savefig(path.with_suffix(".png"), dpi=300)
    return path


# --- the window -------------------------------------------------------------------
# Same window as plot_takes_picker, with our own draw(), selection file and title.

class FreqPicker(ptp.Picker):
    def __init__(self, root, rels):
        super().__init__(root, rels)
        self.win.title("Frequency analysis")
        # extra button under the plot (self.status sits in the right-hand frame)
        ttk.Button(self.status.master, text="Export figure (PDF)", command=self.export).pack(anchor="e")

    def export(self):
        """Ask for a file name, then save the EXPORT_PANELS for the paper."""
        if not _last:
            self.set_status("Press Plot first, then Export")
            return
        Path(EXPORT_DIR).mkdir(parents=True, exist_ok=True)
        name = "freq_" + (_last["common"].replace("/", "_") or "analysis") + f"_{SIGNAL}_{BODY}_{'_'.join(EXPORT_PANELS)}.pdf"
        path = filedialog.asksaveasfilename(initialdir=EXPORT_DIR, initialfile=name, defaultextension=".pdf",
                                            filetypes=[("PDF", "*.pdf")])
        if not path:                                     # cancelled
            return
        try:
            out = export(path)
            self.set_status(f"Saved {out} (+ .png)")
            print(f"Saved {out} and {out.with_suffix('.png')}")
        except Exception as e:
            print(f"Export failed: {e}")
            self.set_status(f"Export failed: {e}")

    def load_selection(self):
        try:
            return json.loads(SELECTION_FILE.read_text())
        except Exception:
            return {}

    def save_selection(self):
        try:
            SELECTION_FILE.write_text(json.dumps({"checked": sorted(self.checked)}, indent=1))
        except Exception as e:
            print(f"Could not save selection: {e}")

    def plot(self):
        rels = [r for r in self.rels if r.as_posix() in self.checked]
        self.win.config(cursor="watch")
        self.win.update_idletasks()
        try:
            summary = draw(self.fig, self.root, rels, status=self.set_status)
        except Exception as e:
            print(f"Plot failed: {e}")
            summary = f"Plot failed: {e}"
        self.canvas.draw()
        self.set_status(summary)
        self.win.config(cursor="")
        self.save_selection()


# --- main --------------------------------------------------------------------
if __name__ == "__main__":
    rels = ptp.find_takes(ROOT)
    print(f"Found {len(rels)} take(s) under {ROOT}")
    FreqPicker(ROOT, rels)
    tk.mainloop()

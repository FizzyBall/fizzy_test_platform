"""
Thesis figure: IMU vs OptiTrack angular velocity for one run, per axis, from the start of the motion.
The window used for the sync + mounting fit is shaded. Sized for one column; fonts, colours and lines: plot_style.py.

Change the SETTINGS and press Run. Saves a .pdf (for LaTeX) and a .png (to look at) next to this script.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import compare_imu as c
import plot_style as ps
import paths


# =============================================================================
# SETTINGS
# =============================================================================
TAKE = "09_10/Constant_Effort/A_1_30s/Take 2026-10-09 10.17.35 AM.csv"     # below compare_imu.TAKE_ROOT
IMU  = "constant_effort_u+1.00_20261009_101827_run4.csv"                    # somewhere below compare_imu.IMU_ROOT

T_END   = 8            # s after the start to show (None -> until the end of the recording)
HEIGHT  = 4.2            # inch
OUT     = paths.FIGURES / "imu_vs_optitrack"    # saved as .pdf and .png
# =============================================================================


# --- data -----------------------------------------------------------------------
imu_path = next(p for p in c.find_imu_files(c.IMU_ROOT) if p.name == IMU)
d = c.analyse(c.load_take(c.TAKE_ROOT / TAKE)[1], imu_path, "Pendulum", "Frame")
if "imu_error" in d:
    raise RuntimeError(d["imu_error"])
i = d["imu"]

t = i["t"] - i["t_start"]                                  # t = 0 at the start of the motion
show = (t >= 0) & (t <= (T_END if T_END is not None else np.inf))
w_opt = np.degrees(i["w_o"][show])
w_imu = np.degrees(i["gyro_rb"][show])
t = t[show]

# --- figure ---------------------------------------------------------------------
fig, axs = plt.subplots(3, 1, figsize=(ps.WIDTH, HEIGHT), sharex=True)

for k, ax in enumerate(axs):
    ax.axvspan(0, c.SYNC_WINDOW, color="#d9d9d9", alpha=0.6, lw=0, zorder=0)
    ax.plot(t, w_opt[:, k], **ps.MEASURED, label="OptiTrack", zorder=2)
    ax.plot(t, w_imu[:, k], **ps.MODEL, label="IMU", zorder=3)
    ax.set_ylabel(rf"$\omega_{'xyz'[k]}$ [deg/s]", labelpad=0)
    ax.yaxis.set_major_locator(plt.MultipleLocator(500))
    ax.grid(**ps.GRID)

axs[0].text(c.SYNC_WINDOW / 2, 0.97, "fit window", transform=axs[0].get_xaxis_transform(),
            ha="center", va="top", fontsize=ps.SMALL, color="#555555")
axs[0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, **ps.LEGEND)
axs[-1].set_xlabel("time since start of motion [s]")
axs[-1].set_xlim(0, t[-1])
fig.align_ylabels(axs)
fig.tight_layout(pad=0.2, h_pad=0.4)

fig.savefig(OUT.with_suffix(".pdf"))
fig.savefig(OUT.with_suffix(".png"), dpi=200)
print(f"Saved {OUT.with_suffix('.pdf')} and .png")
print(f"For the caption - correlation outside the fit window (whole run), x/y/z: "
      f"{i['corr'][0]:.3f} / {i['corr'][1]:.3f} / {i['corr'][2]:.3f}")
plt.show()

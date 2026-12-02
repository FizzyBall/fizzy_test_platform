"""
Velocities and accelerations from the rigid-body positions made by optitrack_io_positions.py.

Positions are low-pass filtered first (zero-phase Butterworth), then differentiated twice.
Without the filter, the mm-level marker noise blows up into huge accelerations.

Usage in another script:

    from optitrack_io_positions import load_take
    from kinematics import differentiate, save_kinematics
    meta, rb = load_take(path)
    kin = differentiate(rb, cutoff_hz=10)
"""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.signal import butter, filtfilt

from optitrack_io_positions import load_take


# --- SETTINGS -------------------------------------------------------------
# The filter removes everything faster than CUTOFF_HZ. The real motion of the setup is slow
# (a few Hz at most), the marker noise is fast, so a cutoff in between keeps the motion and drops the noise.
#   Too low  -> real peaks in the acceleration get flattened.
#   Too high -> noise comes through (and differentiating twice makes noise MUCH bigger).
# Check on the plot in __main__: the filtered position should follow the raw position closely.
CUTOFF_HZ = 6
ORDER     = 4       # Butterworth order: how steep the filter cuts off above CUTOFF_HZ.
                    # filtfilt runs the filter twice, so the effective order is 2x this.


def bodies(rb):
    """Body names that have x, y and z position columns. "Pendulum_x" -> "Pendulum"."""
    # Loop over all column names, keep those ending in "_x" (e.g. "Pendulum_x"),
    # and only if the matching "_y" and "_z" columns also exist.
    # c[:-2] cuts off the last 2 characters: "Pendulum_x" -> "Pendulum".
    # Columns like "frame" and "time" don't end in "_x", so they are skipped.
    return [c[:-2] for c in rb.columns
            if c.endswith("_x") and f"{c[:-2]}_y" in rb and f"{c[:-2]}_z" in rb]


def differentiate(rb, cutoff_hz=CUTOFF_HZ, order=ORDER):
    """Filtered positions, velocities and accelerations for every rigid body.

    Units follow the input: Motive exports millimeters, so velocities are mm/s and accelerations mm/s².
    cutoff_hz=None skips the filter (unfiltered, to compare with the filtered result).

    Returns
    -------
    kin : DataFrame - frame, time, and per body: <Body>_x.. (filtered), <Body>_vx.., <Body>_ax..
    """
    # 1. time and sample rate
    t  = rb["time"].to_numpy()                           # time stamps [s], as a numpy array
    # np.diff(t) = time between consecutive frames (1/120 s at 120 Hz).
    # The median is used instead of the mean, so one odd time step can't change the result.

    # Not that necessary, sinc the timesteps should be very regular, but it is a good sanity check.
    fs = 1 / np.median(np.diff(t))                       # sample rate [Hz]

    # 2. design the low-pass filter
    # butter() wants the cutoff as a fraction of the Nyquist frequency (= half the sample rate,
    # the highest frequency that can be represented). At 120 Hz: 10 / 60 = 0.167.
    # It returns the filter coefficients b and a, which filtfilt uses below.
    #    (only when a cutoff is given; cutoff_hz=None -> no filter)
    if cutoff_hz is not None:
        b, a = butter(order, cutoff_hz / (fs / 2))

    # 3. start the output table with the frame and time columns, so it can be matched to the positions later
    kin = rb[["frame", "time"]].copy()

    # 4. for every body and every axis: filter, then differentiate twice
    for body in bodies(rb):                              # "Origin", "Base", "Pendulum", ...
        for comp in "xyz":                               # loops over the letters "x", "y", "z"
            # 4a. filter the position.
            #     filtfilt runs the filter forward and then backward in time. A normal filter delays the
            #     signal a bit; running it backward undoes that delay exactly ("zero-phase").
            #     This matters, because a delay would shift the accelerations in time.
            p = rb[f"{body}_{comp}"].to_numpy()
            if cutoff_hz is not None:
                p = filtfilt(b, a, p)

            # 4b. velocity = change in position over time.
            #     np.gradient uses central differences: v[i] = (p[i+1] - p[i-1]) / (t[i+1] - t[i-1]).
            #     Unlike np.diff, the output has the same length as the input (one value per frame).
            v = np.gradient(p, t)

            # 4c. store filtered position, velocity and acceleration (= gradient of velocity) as new columns.
            #     Example column names: "Pendulum_x", "Pendulum_vx", "Pendulum_ax".
            kin[f"{body}_{comp}"]  = p
            kin[f"{body}_v{comp}"] = v
            kin[f"{body}_a{comp}"] = np.gradient(v, t)

        # 4d. magnitude (length) of the velocity and acceleration vectors: sqrt(x² + y² + z²).
        #     np.linalg.norm with axis=1 does this per row (= per frame) over the 3 columns.
        #     Example column names: "Pendulum_vmag", "Pendulum_amag".
        kin[f"{body}_vmag"] = np.linalg.norm(kin[[f"{body}_vx", f"{body}_vy", f"{body}_vz"]], axis=1)
        kin[f"{body}_amag"] = np.linalg.norm(kin[[f"{body}_ax", f"{body}_ay", f"{body}_az"]], axis=1)
    return kin


def save_kinematics(kin, raw_file, raw_root, out_root, cutoff_hz=CUTOFF_HZ):
    """Save kin under out_root, mirroring the folder structure below raw_root (like save_take).
    The cutoff is put in the file name, so files made with different settings don't overwrite each other."""
    raw_file = Path(raw_file)                            # the original raw Motive CSV
    relative = raw_file.relative_to(raw_root)            # the part after "Testing Data\" -> OptiTrack\08_10\...\A_1\Take ... PM.csv

    # Same folder structure as the raw data, but under out_root.
    # File name example: "Take 2026-10-08 02.41.04 PM_kin_10Hz.csv"
    #   (:g formats the number without unneeded decimals: 10 -> "10", 7.5 -> "7.5")
    out_file = Path(out_root) / relative.parent / f"{raw_file.stem}_kin_{cutoff_hz:g}Hz.csv"
    out_file.parent.mkdir(parents=True, exist_ok=True)   # create the folders if they don't exist yet
    kin.to_csv(out_file, index=False)                    # index=False: don't write pandas' row numbers as an extra column
    return out_file


if __name__ == "__main__":
    # Only runs when this file is run directly, not when it is imported (see optitrack_io_positions.py).
    import matplotlib.pyplot as plt

    import paths
    raw_root = paths.DATA
    out_root = paths.REPO / "processed" / "kinematics"

    path = raw_root / r"OptiTrack\27_10\balanced\smallsine_slow\Take 2026-10-27 11.47.12 AM.csv"

    # 1. load the positions (gaps are already filled by load_take)
    meta, rb = load_take(path)

    # 2. filter + differentiate
    kin = differentiate(rb)
    print("bodies:", bodies(rb), "| shape:", kin.shape)

    # 3. save
    out_file = save_kinematics(kin, path, raw_root, out_root)
    print("saved to:", out_file)

    # 4. quick check: raw vs filtered position, velocity, acceleration for one body/axis.
    #    bodies(rb)[2] picks the 3rd body in the list; change the index or comp to look at another one.
    body, comp = bodies(rb)[-1], "amag"
    fig, axs = plt.subplots(3, 1, figsize=(11, 7), sharex=True)      # 3 plots under each other, same time axis
    axs[0].plot(rb["time"], rb[f"{body}_{comp}"], lw=0.8, label="raw")
    axs[0].plot(kin["time"], kin[f"{body}_{comp}"], lw=0.8, label=f"filtered {CUTOFF_HZ} Hz")
    axs[1].plot(kin["time"], kin[f"{body}_v{comp}"], lw=0.8)
    axs[2].plot(kin["time"], kin[f"{body}_a{comp}"], lw=0.8)
    for ax, lab in zip(axs, ["position [mm]", "velocity [mm/s]", "acceleration [mm/s²]"]):
        ax.set_ylabel(lab); ax.grid(alpha=0.3)
    axs[0].set_title(f"{body} {comp}", loc="left"); axs[0].legend(frameon=False, fontsize=8)
    axs[-1].set_xlabel("time [s]")
    fig.tight_layout()
    plt.show()

"""
Loading and preprocessing of OptiTrack Motive CSV exports. It is based on code in step1_look.py, but put into easy to use functions.

--- Change to optitrack_io.py:
file now looks for positions, not rotations, and saves the rigid body data to a new CSV file. 
The rigid body data is saved in a new folder, mirroring the folder structure of the raw data. This way, the processed data is organized and easy to find.
Usage in another script:

    from optitrack_io import load_take, save_take
    meta, rb = load_take(path)
"""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp


# Motive body names -> names used in the processed data (after spaces are removed).
RENAME = {"RigidBody001": "Origin","Frame": "Base"}


def make_name(typ, name, quantity, comp):
    """Turn the 4 header descriptions of one column into a short name."""
    name = name.replace(" ", "").replace(":", "_")
    body, _, rest = name.partition("_")           # "RigidBody001_Marker001" -> "RigidBody001", "Marker001"
    name = RENAME.get(body, body) + (f"_{rest}" if rest else "") # Stick names together, and add the marker name if it exists. "RigidBody001_Marker001" -> "Origin_Marker001"
    comp = comp.lower()                 # rename "X" -> "x", "Y" -> "y", "Z" -> "z", "W" -> "w"
    if typ == "Rigid Body":
        if quantity == "Rotation":      #Example:
            return f"{name}_q{comp}"    # OuterRing_qw  (dropped later, but kept unique)
        return f"{name}_{comp}"         # OuterRing_x
    if typ == "Rigid Body Marker":
        #Ideal = the marker's position in the rigid body's local frame,
        #  before rotation and translation.
        return f"{name}_ideal_{comp}"   # Pendulum_Marker001_ideal_x.
    return f"{name}_{comp}"             # Pendulum_Marker001_x


# --- FILLING GAPS-------------------------------------------------------
# For all data, we need to make sure that there are no missing frames. If there are
# missing frames, interpolation can be used to fill the gaps. 
# This is important for the analysis, as missing frames can lead to incorrect results.

def fill_gaps(rb, max_gap=10, name=""):
    """Fill missing frames: slerp for quaternions, linear interpolation for positions.

    Prints how many frames were missing, and warns if a gap is longer than max_gap frames.
    """
    # 1. which rows have missing values?
    missing = rb.isna().any(axis=1)
    if not missing.any():
        return rb

    # 2. how long is each gap?
    gap_id  = (missing != missing.shift()).cumsum()
    lengths = missing.groupby(gap_id).sum()
    lengths = lengths[lengths > 0]
    print(f"{name}: {missing.sum()} missing frames in {len(lengths)} gap(s), longest {lengths.max()} frames")
    if lengths.max() > max_gap:
        print(f"WARNING: {name} has a gap of {lengths.max()} frames (> {max_gap}); interpolation may be inaccurate")

    rb = rb.copy()
    t  = rb["time"].to_numpy()

    #UPDATE: for positions, we don't need to slerp the quaternions, so we can skip that part. We only need to linearly interpolate the positions.

    # # 3. quaternions: slerp, per body
    # for body in [c[:-3] for c in rb.columns if c.endswith("_qw")]:     # "Pendulum_qw" -> "Pendulum"
    #     qcols = [f"{body}_qx", f"{body}_qy", f"{body}_qz", f"{body}_qw"]
    #     valid = rb[qcols].notna().all(axis=1).to_numpy()                # True where the quaternion exists
    #     if valid.all():
    #         continue                                                    # this body has no gaps

    #     slerp = Slerp(t[valid], R.from_quat(rb.loc[valid, qcols].to_numpy()))   # build from the good frames
    #     t_gap = np.clip(t[~valid], t[valid][0], t[valid][-1])                    # keep times inside the known range
    #     rb.loc[~valid, qcols] = slerp(t_gap).as_quat()                           # evaluate at the missing times

    # # 4. positions (everything still missing): linear interpolation
    rb = rb.interpolate(method="linear", limit_direction="both")

    return rb


def load_take(path):
    """Read one Motive CSV export.

    Returns
    -------
    meta : dict   - metadata from line 1 (all values are strings). Contains take, frame count, frame rate, etc.
    rb   : DataFrame - frame, time + the rigid-body positions (x, y, z per body)
    """
    # 1. metadata
    with open(path) as f:   # opens file, calls it f.
        #   Side note: with() opens a file and automatically closes it when done. This is preferred over f = open(path).
        parts = f.readline().strip().split(",")
    meta = dict(zip(parts[0::2], parts[1::2]))

    # 2. data + header rows
    df    = pd.read_csv(path, skiprows=7, header=None)  # Dataframe with the data, no header row
    hdr_T = pd.read_csv(path, skiprows=2, nrows=5, header=None).T   # DataFram with header metadata

    # 3. column names
    names = []
    for col in hdr_T.index:                             # col = 0, 1, 2, ..., 513
        typ, name, _id, quantity, comp = hdr_T.loc[col] # unpack the 5 header rows
        if col == 0:
            names.append("frame")
        elif col == 1:
            names.append("time")
        else:
            names.append(make_name(typ, name, quantity, comp))
    df.columns = names

    # 4. keep only frame, time and rigid-body POSITIONS
    #    hdr_T[0] = type ("Rigid Body", "Rigid Body Marker", ...), hdr_T[3] = quantity ("Rotation", "Position")
    is_rb = ((hdr_T[0] == "Rigid Body") & (hdr_T[3] == "Position")).to_numpy(copy=True)
    #Also make sure to keep the frame and time columns, which are not rigid bodies.
    is_rb[0] = True
    is_rb[1] = True
    # all rows, only the True columns
    rb = df.loc[:, is_rb].copy()
    # 5. sanity check: did we read every frame?
    expected = int(meta["Total Exported Frames"])
    if len(rb) != expected:
        print(f"WARNING: {path} has {len(rb)} rows, metadata says {expected}")

    # Interpolate the missing frames, if any. This is important for the analysis, as missing frames can lead to incorrect results.
    rb = fill_gaps(rb, name=Path(path).name)

    return meta, rb


def save_take(rb, raw_file, raw_root, out_root):
    """Save rb under out_root, mirroring the folder structure below raw_root.
    
    Parameters
    ----------
    rb : DataFrame
        The rigid body data to save.
    raw_file : str
        The path to the original raw file.
    raw_root : Path
        The root directory of the raw data.
    out_root : Path
        The root directory where the processed data will be saved.

    Returns
    -------
    Path
        The path to the saved file.
    """
    raw_file = Path(raw_file) # the original CSV file, and the full path to it.
    relative = raw_file.relative_to(raw_root) # the part after "Testing Data\" -> OptiTrack\08_10\...\A_1\Take ... PM.csv
    
    # Create the output file path, mirroring the folder structure. Here, a new folder is created in a new directory, 
    # so the processed data is organized and easy to find. 
    out_file = Path(out_root) / relative.parent / (raw_file.stem + "_rigidbodies.csv")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    rb.to_csv(out_file, index=False)
    return out_file


if __name__ == "__main__":      
    # Weird line i have never used myself, but seen in other scripts. 
    #It means: if this script is run directly, do the following. If it is imported, don't do the following.
    # CONLUSION: This way, you can write scripts that can be used as modules (imports) or run directly (for testing).
    import paths
    raw_root = paths.DATA
    out_root = paths.REPO / "processed" / "positions"

    path = raw_root / r"OptiTrack\27_10\balanced\smallsine_slow\Take 2026-10-27 11.47.12 AM.csv"

    meta, rb = load_take(path)
    print(meta["Capture Frame Rate"], rb.shape)

    out_file = save_take(rb, path, raw_root, out_root)
    print("saved to:", out_file)
"""
Joint angles of the gimbal from OptiTrack takes.

A joint angle is how much a body turned relative to the body it is mounted on (e.g. Pendulum in
InnerRing), about that joint's own axis. Every gimbal joint has one axis, so this is a clean 1-DOF
angle (no Euler-sequence jumps). The axis is found from the data.

    from joint_angles import load_runs
    runs = load_runs(folder, rows=[("Pendulum", "InnerRing"), ("InnerRing", "OuterRing")])
    run = runs[0]   ->  run["t"] (0 at onset), run["angles"][0], run["angles"][1]  [deg]
"""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from optitrack_io import load_take
import paths

ROOT = paths.OPTITRACK


def rotation(rb, body):
    """All quaternions of one body as a scipy Rotation."""
    return R.from_quat(rb[[f"{body}_qx", f"{body}_qy", f"{body}_qz", f"{body}_qw"]].to_numpy())


def joint_rotation(rb, child, parent):
    """Rotation of child in parent's frame, relative to the first frame (so it starts at 0)."""
    rel = rotation(rb, parent).inv() * rotation(rb, child)
    return rel * rel[0].inv()


def joint_axis(rotations):
    """The axis a joint turns about: the main direction of all rotation vectors of all runs together.
    Its sign is chosen so the largest component is positive, so every run of a test uses the same sign."""
    rv = np.vstack([r.as_rotvec() for r in rotations])
    axis = np.linalg.eigh(rv.T @ rv)[1][:, -1]            # eigenvector with the largest eigenvalue
    return axis * np.sign(axis[np.argmax(np.abs(axis))])


def angle_about(rot, axis):
    """Signed angle [deg] of a rotation about a fixed axis (the 'twist' part), unwrapped."""
    q = rot.as_quat()                                       # x, y, z, w
    return np.degrees(np.unwrap(2 * np.arctan2(q[:, :3] @ axis, q[:, 3])))


def load_runs(folder, rows, cut=0, threshold=10, skip=(), n_runs=None, root=ROOT):
    """All runs (Take*.csv) in root/folder.

    rows      - list of (child, parent) joints; the first one is used to find t = 0
    cut       - s; ignore the start of each recording
    threshold - deg; t = 0 where the first joint has moved more than this
    skip      - takes to leave out (part of the file name is enough)
    n_runs    - keep only the first n runs (None -> all)

    Returns a list of dicts: name, t (0 at onset), angles (one array [deg] per row, 0 = rest level before onset).
    """
    paths = [p for p in sorted((Path(root) / folder).glob("Take*.csv")) if not any(s in p.name for s in skip)]
    paths = paths[:n_runs]
    rbs = []
    for p in paths:
        rb = load_take(p)[1]
        rbs.append(rb[rb["time"] >= cut].reset_index(drop=True))

    rots = {joint: [joint_rotation(rb, *joint) for rb in rbs] for joint in rows}
    axes = {joint: joint_axis(r) for joint, r in rots.items()}

    runs = []
    for k, (path, rb) in enumerate(zip(paths, rbs)):
        angles = [angle_about(rots[joint][k], axes[joint]) for joint in rows]
        moved = np.abs(angles[0]) > threshold
        if not moved.any():
            print(f"{path.name}: {rows[0][0]} never moves more than {threshold} deg, skipped")
            continue
        i0 = int(np.argmax(moved))
        t = rb["time"].to_numpy() - rb["time"].iloc[i0]          # t = 0 at the onset
        rest = (t >= -0.5) & (t <= -0.1)                         # just before the onset: still at rest
        if not rest.any():
            rest = slice(0, 1)
        runs.append({"name": path.stem.replace("Take ", ""), "t": t,
                     "angles": [a - np.mean(a[rest]) for a in angles]})
    return runs

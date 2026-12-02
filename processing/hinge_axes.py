"""
Fixed hinge axes per test session (2026-11-13). Background: HINGE_AXES_NOTES.md.

Why
---
mocap_to_q.hinge_angle used to fit each hinge axis again for every take, from how that joint
rotated in the take. That works when the joint moves a lot. When it hardly moves (the inner
ring in the balanced push runs turns only 1-5 deg), the "rotation" is mostly marker noise and
the fitted axis can be tens of degrees off. imu_offsets uses the axes to find the true starting
angles, so a wrong axis gave wrong starting angles (q3 at rest up to 33 deg off, q2 a few deg).

The hinges are physically fixed in the rigid bodies, and the Motive rigid bodies were not
redefined during a test day. So the axis is the same in every take of a session: fit it once,
from the takes where the joint moves a lot, and use that fixed axis everywhere.

Per session, not per day: between the 27_10 sessions the pendulum + rod were turned 180 deg on
the inner ring, which changes the pendulum hinge as seen from the InnerRing body.

Saved axes (JSON), all unit vectors in Motive BODY frames:
    q1        : Frame -> OuterRing hinge, in the OuterRing frame
    q2        : OuterRing -> InnerRing hinge, in the InnerRing frame
    q3        : InnerRing -> Pendulum hinge, in the Pendulum frame
    q3_parent : the same pendulum hinge, in the InnerRing frame (imu_offsets: ring-plane normal)

Usage
-----
    from hinge_axes import load_axes
    axes = load_axes("27_10", "balanced")          # dict of np arrays
    offs = imu_offsets(take, hinges=h, axes=axes)
    kin  = load_q(take, hinges=h, zero_offsets=offs, axes=axes)

Refit (only needed for a new test day / session):
    python hinge_axes.py
"""
import json
from pathlib import Path

import numpy as np

from mocap_to_q import load_take, get_rotation, hinge_angle, HINGES
import paths

AXES_FILE = Path(__file__).resolve().parent / "hinge_axes.json"
OPT_ROOT = paths.OPTITRACK

# A take is used for the fit of a hinge only if that joint turned at least this much in the
# take [deg]: then the rotation is far above the marker noise and the axis is well defined.
MIN_RANGE_DEG = {"q1": 20.0, "q2": 20.0, "q3": 90.0}
MAX_SWING_DEG = 5.0          # frames with more off-axis rotation are glitches, left out

# Sessions: folders (relative to OPT_ROOT) with the takes of that session. Sub-folders are
# included. The hand-spin calibration takes ("First Orientation") are left out.
SESSIONS = {
    ("27_10", "balanced"):   {"folders": ["27_10/balanced"], "exclude": []},
    ("27_10", "unbalanced"): {"folders": ["27_10/unbalanced"], "exclude": ["First Orientation"]},
}


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def take_axes(path, hinges=HINGES):
    """Per-take fitted axes and how far each joint turned: {name: (axis, range_deg)}."""
    _, rb = load_take(path)
    out = {}
    for name, (parent, child, axis_ref, _) in hinges.items():
        rel = get_rotation(rb, parent).inv() * get_rotation(rb, child)
        angle, swing, axis = hinge_angle(rel, axis_ref)
        good = np.degrees(swing) < MAX_SWING_DEG
        q = np.unwrap(angle[good])
        out[name] = (axis, float(np.degrees(np.ptp(q))) if good.any() else 0.0)
        if name == "q3":
            # pendulum hinge in the InnerRing frame (median over the clean frames)
            out["q3_parent"] = (_unit(np.median(rel[good].apply(axis), axis=0)), out[name][1])
    return out


def fit_session(day, session, hinges=HINGES, verbose=True):
    """Fixed axes of one session: median of the per-take axes of the takes with a large range."""
    cfg = SESSIONS[(day, session)]
    takes = sorted({p for f in cfg["folders"] for p in (OPT_ROOT / f).rglob("Take*.csv")
                    if not any(x in str(p) for x in cfg["exclude"])})
    per_take = {}
    for p in takes:
        try:
            per_take[p] = take_axes(p, hinges)
        except Exception as ex:                    # unreadable take: skip it
            print(f"  skipped {p.name}: {ex}")
    result = {"day": day, "session": session, "axes": {}, "fit": {}}
    for name in ("q1", "q2", "q3", "q3_parent"):
        lim = MIN_RANGE_DEG["q3" if name == "q3_parent" else name]
        used = [(p, a) for p, d in per_take.items() for (a, rng) in [d[name]] if rng >= lim]
        if not used:
            raise RuntimeError(f"{day} {session}: no take with {name} range >= {lim} deg")
        A = np.array([a for _, a in used])
        A *= np.sign(A @ A[0])[:, None]           # same sign before averaging
        ax = _unit(np.median(A, axis=0))
        spread = np.degrees(np.arccos(np.clip(np.abs(A @ ax), 0, 1)))
        # how far the per-take fits of ALL takes are from the fixed axis (shows the problem)
        all_err = {p.name: float(np.degrees(np.arccos(np.clip(abs(d[name][0] @ ax), 0, 1))))
                   for p, d in per_take.items()}
        result["axes"][name] = ax.tolist()
        result["fit"][name] = {"min_range_deg": lim, "n_takes": len(used),
                               "takes": [p.name for p, _ in used],
                               "spread_used_max_deg": float(spread.max()),
                               "per_take_fit_error_deg": all_err}
        if verbose:
            print(f"  {name:9s}: {len(used):2d} takes, spread of the used takes max {spread.max():.2f} deg; "
                  f"per-take fit of all takes off by up to {max(all_err.values()):.1f} deg")
    return result


def load_axes(day, session, path=AXES_FILE):
    """Fixed axes of one session as {name: np.array}. Raises KeyError if not fitted."""
    data = json.loads(Path(path).read_text())
    return {k: np.asarray(v) for k, v in data[f"{day}/{session}"]["axes"].items()}


if __name__ == "__main__":
    out = {}
    for day, session in SESSIONS:
        print(f"=== {day} {session}")
        out[f"{day}/{session}"] = fit_session(day, session)
    AXES_FILE.write_text(json.dumps(out, indent=1))
    print("saved", AXES_FILE)

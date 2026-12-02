"""
Can the IMU alone replace OptiTrack? Compares the IMU ORIENTATION (not just angular speed) with OptiTrack
for every paired take of one session, and the hinge angles q1, q2, q3 recovered from it.

Per pair:
1. sync + mount fit exactly as in compare_imu.py (|w| matching, Kabsch on the gyro);
2. the IMU orientation is aligned to OptiTrack ONCE, at rest just before the motion starts;
3. from then on (to the end of the overlap) the error is split into
     tilt - how far the IMU's "up" is off (roll/pitch; the accelerometer references this to gravity)
     yaw  - rotation error about the vertical (no gravity reference -> drifts)
4. q1 (OuterRing in Frame), q2 (InnerRing in OuterRing), q3 (Pendulum in InnerRing):
     OptiTrack: measured directly between the rings (true hinge angles)
     IMU      : Pendulum-in-Frame orientation split over the three hinge axes (Davenport angles),
                the way you would do it with only the IMU on the pendulum.
Saves imu_orientation_results.csv and prints a table.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
import compare_imu as c
import compare_imu_batch as cb
from joint_angles import joint_axis
import paths

FILTER  = "27_10"
REST    = (1.5, 0.3)        # s before the motion start used as the rest pose (from, to)
OUT_CSV = paths.FIGURES / "imu_orientation_results.csv"


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def twist(rot, axis):
    """Signed angle [deg] of each rotation about axis."""
    q = rot.as_quat()
    a = 2 * np.arctan2(q[:, :3] @ axis, q[:, 3])
    return np.degrees((a + np.pi) % (2 * np.pi) - np.pi)


def unit_perp(v, ref):
    v = v - (v @ ref) * ref
    return v / np.linalg.norm(v)


def analyse_pair(take, imu_path):
    rb = c.load_take(take)[1]
    t_opt = rb["time"].to_numpy()
    Rf, Ro, Ri, Rp = (c.get_rotation(rb, b) for b in ["Frame", "OuterRing", "InnerRing", "Pendulum"])

    # --- sync + mount (same as compare_imu.py) ---
    t_imu, R_imu, gyro = c.load_imu(imu_path)
    w_opt = c.body_rate(Rp, t_opt)
    offset, t0, _ = c.find_offset(t_opt, w_opt, t_imu, gyro)
    ti = t_imu + offset
    both = (t_opt >= ti[0]) & (t_opt <= ti[-1])
    t = t_opt[both]
    g = np.column_stack([np.interp(t, ti, gyro[:, k]) for k in range(3)])
    fit = (t >= t0) & (t <= t0 + c.SYNC_WINDOW)
    M = R.from_matrix(c.fit_mount(g[fit], w_opt[both][fit])).inv()

    q = R_imu.as_quat()
    flip = np.cumsum(np.r_[0, np.sum(q[1:] * q[:-1], axis=1) < 0]) % 2 == 1
    q[flip] *= -1
    R_imu_t = R.from_quat(np.column_stack([np.interp(t, ti, q[:, k]) for k in range(4)])) * M
    Rf, Ro, Ri, Rp = Rf[both], Ro[both], Ri[both], Rp[both]

    # --- align once, at rest ---
    rest = (t >= t0 - REST[0]) & (t <= t0 - REST[1])
    if rest.sum() < 10:
        raise RuntimeError("no rest period before the motion")
    W = (Rp[rest] * R_imu_t[rest].inv()).mean()
    R_est = W * R_imu_t                                   # IMU's estimate of the pendulum, world axes

    # --- hinge axes from OptiTrack ---
    J1, J2, J3 = Rf.inv() * Ro, Ro.inv() * Ri, Ri.inv() * Rp
    a1 = joint_axis([J1 * J1[0].inv()])                   # in Frame axes
    a2 = joint_axis([J2 * J2[0].inv()])                   # in OuterRing axes
    a3 = joint_axis([J3 * J3[0].inv()])                   # in InnerRing axes
    up = Rf[rest].mean().apply(a1)                         # yaw axis = vertical (world axes)

    ev = t >= t0                                           # evaluate from the motion start on
    E = R_est[ev] * Rp[ev].inv()                           # error rotation, world axes
    tilt = np.degrees(np.arccos(np.clip(np.sum(Rp[ev].inv().apply(up) * R_est[ev].inv().apply(up), axis=1), -1, 1)))
    yaw = twist(E, up)

    # OptiTrack hinge angles (0 at rest)
    q_opt = []
    for J, a in [(J1, a1), (J2, a2), (J3, a3)]:
        ang = np.degrees(np.unwrap(np.radians(twist(J * J[rest].mean().inv(), a))))
        q_opt.append(ang)
    # IMU: Pendulum in Frame split over the hinge axes, all in Frame axes at the rest pose
    O0, I0 = J1[rest].mean(), (J1 * J2)[rest].mean()
    A1 = a1
    A2 = unit_perp(O0.apply(a2), A1)
    A3 = unit_perp(I0.apply(a3), A2)
    P0 = (Rf[rest].inv() * Rp[rest]).mean()
    def hinges(Rpend):
        d = (Rf.inv() * Rpend * P0.inv()).as_davenport(np.array([A1, A2, A3]), "intrinsic")
        return np.degrees(np.unwrap(d, axis=0)).T
    q_imu = hinges(R_est)
    q_chk = hinges(Rp)                                     # same split on OptiTrack: method check

    row = dict(take=take.relative_to(c.TAKE_ROOT).as_posix(), imu=imu_path.name,
               tilt_rms=rms(tilt), tilt_max=tilt.max(), yaw_rms=rms(yaw), yaw_end=yaw[-1],
               q1_range=np.ptp(q_opt[0][ev]), q2_range=np.ptp(q_opt[1][ev]), q3_range=np.ptp(q_opt[2][ev]),
               duration=t[ev][-1] - t[ev][0])
    for k in range(3):
        row[f"q{k+1}_err_rms"] = rms(q_imu[k][ev] - q_opt[k][ev])
        row[f"q{k+1}_method_rms"] = rms(q_chk[k][ev] - q_opt[k][ev])
    return row


def main():
    cb.FILTER = FILTER
    pairs = cb.make_pairs(c.TAKE_ROOT, c.find_imu_files(c.IMU_ROOT))
    rows = []
    for take, imu, dt in pairs:
        print(f"--- {take.name} + {imu.name}")
        try:
            rows.append(analyse_pair(take, imu))
        except Exception as e:
            print(f"    failed: {e}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, float_format="%.2f")
    pd.set_option("display.width", 250)
    cols = ["take", "tilt_rms", "yaw_rms", "yaw_end", "q1_err_rms", "q2_err_rms", "q3_err_rms",
            "q1_method_rms", "q2_method_rms", "q3_method_rms", "q1_range", "q2_range", "q3_range", "duration"]
    print(df[cols].round(1).to_string())
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()

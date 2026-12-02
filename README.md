# fizzy_test_platform

Model, analysis code and measurement data of the MSc thesis *Design and Evaluation of an Experimental Test Platform
for an Underactuated Spherical Robot* (Finn Hoffmann, Delft University of Technology, 2026).

Fizzy is a soft spherical robot driven by a single eccentric pendulum (FizzyBall project). The test platform holds
Fizzy's pendulum inside two nested rings (a gimbal): the outer ring yaws, the inner ring pitches and the pendulum rolls
about its motor axle. The motion was measured with OptiTrack motion capture and the IMU on the pendulum, and
compared with a multibody model derived with Kane's method (SymPy).

Every figure, table and number in the results of the paper can be regenerated from this repository; see
[`docs/reproduction.md`](docs/reproduction.md) for the full list with the paper values next to the reproduced values.

## Contents

```
model/
  simulation_ypr.ipynb          model in the yaw-pitch-roll (ZYX) frames of the paper -> Fig. 14, Table II
  simulation.ipynb              the same model in the original coordinates of the thesis work (q1, q2, q3)
  test_conventions.py           checks that both conventions give the same motion
  inertia_setup_vs_shell.ipynb  inertia of the rings vs Fizzy's shell -> Fig. 15, Sec. VI-E
processing/
  paths.py                      locations of data/ and figures/ (the only place with paths)
  optitrack_io.py, ...          reading the Motive exports, hinge angles, IMU sync (used by the model and the scripts)
  fit_decay.py, plot_decay.py   hinge friction from the decay tests -> Table III, Fig. 12
  compare_imu.py                interactive: compare the IMU with OptiTrack for one take (take picker)
  compare_imu_batch.py          IMU validation over all takes of 9 Oct -> Sec. VI-A
  imu_orientation_check.py      IMU orientation vs OptiTrack, 27 Oct -> Sec. VI-A
  plot_imu_figure.py            Fig. 11
  analyse_repeatability.py      repeatability of the test movements -> Sec. VI-C
  plot_sine_compare.py          Fig. 13
  frequency_analysis.py         interactive: power spectrum and cutoff choice for any takes (take picker)
  cutoff_frequency_paper.py     Fig. 16 and App. A, with the takes of the paper
  baseline_noise.py             noise level of the measurement at rest -> Sec. VI-D
  plot_takes_picker.py          interactive: plot hinge angles of any takes (take picker)
cad/                            CAD model of the full test setup: Full_assembly.f3z (Fusion), .step, .stl
figures/                        all outputs (figures as .pdf/.png, tables as .csv)
data/                           measurement data (see below)
docs/reproduction.md            paper item -> script -> output -> value in paper -> value reproduced
reproduce_all.py                regenerates everything
```

## Installation

Python 3.14 with the packages in `requirements.txt` (the versions used for the paper):

```
pip install -r requirements.txt
```

`tkinter` (part of the standard Python installer) is only needed for the interactive take pickers.

## Reproducing the results

```
python reproduce_all.py                 # everything, about 15 minutes
python reproduce_all.py --skip-model    # only the data processing, about 1 minute
```

The notebooks can also be opened and run in Jupyter or VS Code (run all cells from top to bottom). The scripts in
`processing/` can be run one by one from that folder.

**Filter sensitivity check (paper Sec. VI-D3).** The low-pass cutoff of the measured angles is set in one place,
`CUTOFF_MEAS` in the input cell of `model/simulation_ypr.ipynb` (10 Hz in the paper). Running the notebook with 4 Hz
writes its results to `figures/cutoff_4Hz/` and the comparison to `figures/cutoff_4Hz_vs_10Hz.csv`;
`reproduce_all.py` does both runs.

## Data

| Folder | What |
|---|---|
| `data/OptiTrack/09_10/` | large inputs, balanced (5 runs per test): constant effort ±1, sinusoid A = 1, f = 1 Hz, sweep, up-down |
| `data/OptiTrack/27_10/balanced/`, `.../unbalanced/` | small inputs (3 runs per test): swing (`swing150`, `rotate180`), small sinusoid, staircase, push and others |
| `data/Fizzy_IMU/09_10/`, `.../27_10/` | IMU logs of the pendulum for the same runs |
| `data/Decay/05_11/` | free-decay IMU logs for the hinge friction: yaw spin-downs (`decay_yaw/Yaw_1`) and pitch swing-outs (`decay_roll`) |

**OptiTrack files** (`Take <date> <time>.csv`): Motive CSV exports at 120 Hz with, per frame, the position [mm] and
orientation quaternion of the rigid bodies `Frame`, `OuterRing`, `InnerRing` and `Pendulum` (Motive is y-up).

**IMU files** (`<test>_<yyyymmdd>_<hhmmss>_run<n>.csv`): about 105 Hz; time `t_s`, test `phase` (`baseline` = 5 s
still before the input, `actuation`, `swing_out`), commanded effort `command` per `segment`, orientation quaternion,
roll / pitch / yaw, gyroscope, accelerometer and magnetometer. Lines starting with `#` hold the test settings. The time
in the file name is when the log **ended**; that is how an IMU log is paired with its OptiTrack take.

**Sessions on 27 October.** Balanced runs in the morning (10 g counter mass on the axle), unbalanced runs in the
afternoon (no counter mass); between the sessions the pendulum assembly was turned 180 deg about the vertical.
Folders named `swinging` hold runs in which the inner ring swung over the top; `First Orientation` holds hand-spin
calibration takes. In `09_10/Constant_Effort/A_1_30s_alteredBodies` the rigid bodies were redefined in Motive.

## Related repositories

- The pendulum (drivetrain, electronics) and its CAD model come from the FizzyBall project, `FizzyBall/fizzy_hardware`;
  the mass properties used in the model are taken from that CAD model. The pendulum in `cad/Full_assembly` is that
  model; the rings, frame and holders are the test setup of this thesis.
- The firmware of Fizzy is in `FizzyBall/fizzy_firmware` and is not part of this repository.

## License

See [`LICENSE`](LICENSE).

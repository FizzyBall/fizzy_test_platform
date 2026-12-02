"""Locations of the data and the outputs, relative to the repository. All scripts read their paths from here."""
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"                    # measurement data
OPTITRACK = DATA / "OptiTrack"          # Motive CSV exports, one folder per test day
IMU = DATA / "Fizzy_IMU"                # IMU logs of the pendulum, one folder per test day
DECAY = DATA / "Decay" / "05_11"        # free-decay IMU logs (hinge friction)
FIGURES = REPO / "figures"              # all figures and tables made by the scripts
FIGURES.mkdir(exist_ok=True)

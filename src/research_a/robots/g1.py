"""G1 asset locations, contact names and control timing."""
import os
from pathlib import Path

PLAYGROUND = Path(os.getenv("G1_PLAYGROUND", Path.home() / "LIFT-humanoid/mujoco_playground/mujoco_playground")).expanduser()
FEET_NAMES = ("left_foot", "right_foot")
SIM_DT = .002
CONTROL_DECIMATION = 10
CONTROL_DT = SIM_DT * CONTROL_DECIMATION
DEFAULT_MODEL = Path(os.getenv("G1_MODEL", Path.home() / "mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml")).expanduser()

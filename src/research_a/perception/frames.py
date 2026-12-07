"""Pelvis orientation and horizontal heading basis."""
import numpy as np
from scipy.spatial.transform import Rotation


def heading(pose):
    rot = Rotation.from_quat(pose[3:], scalar_first=True).as_matrix()
    forward = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
    return rot, np.array([forward, [-forward[1], forward[0]]])

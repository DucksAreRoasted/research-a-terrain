"""G1 policy and replay use qpos joint order. Only ctrl uses actuator order."""

import mujoco
import numpy as np
import torch


class JointTargets:
    def __init__(self, model, device, *, tgi_pose=False):
        self.linear_actions = False
        ids = model.actuator_trnid[:, 0]
        if (
            (model.nq, model.nv, model.nu) != (36, 35, 29)
            or not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
            or sorted(ids.tolist()) != list(range(1, 30))
            or not np.all(model.jnt_type[1:] == mujoco.mjtJoint.mjJNT_HINGE)
            or not np.all(model.actuator_gear[:, 0] == 1)
        ):
            raise ValueError("Expected 29 directly actuated G1 hinges")
        indices = model.jnt_qposadr[ids] - 7
        joints = ids[np.argsort(indices)]
        self.names = tuple(model.joint(int(j)).name for j in joints)
        if len(set(self.names)) != 29 or not all(self.names):
            raise ValueError("Expected unique named joints")
        self.ctrl_from_joint = torch.tensor(indices, device=device, dtype=torch.long)
        self.joint_from_ctrl = self.ctrl_from_joint.argsort()
        self.default = torch.tensor(
            model.key("init_state").qpos[7:], device=device, dtype=torch.float32
        )
        if tgi_pose:
            for side in ("left", "right"):
                for name, value in (
                    ("hip_pitch", -0.18),
                    ("knee", 0.40),
                    ("ankle_pitch", -0.22),
                ):
                    self.default[self.names.index(f"{side}_{name}_joint")] = value
        lo, hi = model.jnt_range[joints].T.copy()
        if not model.jnt_limited[joints].all():
            raise ValueError("Expected joint limits")
        order = np.argsort(indices)
        limited = model.actuator_ctrllimited[order].astype(bool)
        low, high = model.actuator_ctrlrange[order].T
        lo[limited] = np.maximum(lo[limited], low[limited])
        hi[limited] = np.minimum(hi[limited], high[limited])
        self.lower = torch.tensor(lo, device=device, dtype=torch.float32)
        self.upper = torch.tensor(hi, device=device, dtype=torch.float32)
        if not ((self.lower <= self.default) & (self.default <= self.upper)).all():
            raise ValueError("Invalid initial target or inconsistent limits")

    def targets(self, actions):
        if actions.shape[-1] != 29:
            raise ValueError("Expected 29 normalized joint actions")
        if not self.linear_actions:
            actions = actions.clamp(-1, 1)
        return (self.default + 0.25 * actions).clamp(self.lower, self.upper)

    def controls(self, targets):
        return targets.index_select(-1, self.ctrl_from_joint)

    def from_controls(self, ctrl):
        return ctrl.index_select(-1, self.joint_from_ctrl)

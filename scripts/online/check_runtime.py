"""M0.1 dependency smoke test. No policy, training, or external G1 checkout."""

import hashlib
import json
import platform
from importlib.metadata import version

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML, get_g1_robot_cfg
from mjlab.entity.entity import Entity


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("A working CUDA device is required for the online runtime")
    wp.init()
    model = Entity(get_g1_robot_cfg()).compile()
    if (model.nq, model.nv, model.nu) != (36, 35, 29):
        raise RuntimeError("Expected a floating-base G1 with 29 position targets")
    model.opt.timestep = 0.002
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    ids = model.actuator_trnid[:, 0]
    if sorted(ids.tolist()) != list(range(1, 30)) or not np.all(
        model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
    ):
        raise RuntimeError("Expected one actuator per non-root joint")
    data.ctrl[:] = data.qpos[model.jnt_qposadr[ids]]
    mujoco.mj_forward(model, data)
    with wp.ScopedDevice("cuda:0"):
        gpu_model = mjw.put_model(model)
        gpu_data = mjw.put_data(model, data, nworld=2)
        mjw.step(gpu_model, gpu_data)
        wp.synchronize_device()
        qpos = wp.to_torch(gpu_data.qpos)
        qvel = wp.to_torch(gpu_data.qvel)
        if qpos.shape != (2, 36) or qvel.shape != (2, 35) or not qpos.is_cuda:
            raise RuntimeError("Unexpected batched Warp state")
        if not torch.isfinite(qpos).all() or not torch.isfinite(qvel).all():
            raise RuntimeError("Non-finite state")
        np.testing.assert_allclose(gpu_data.time.numpy(), 0.002, rtol=1e-6)
        torch.testing.assert_close(qpos[0], qpos[1])
        torch.testing.assert_close(qvel[0], qvel[1])
        x = qpos.detach().clone().requires_grad_()
        x.square().mean().backward()
        if not torch.isfinite(x.grad).all() or not x.grad.abs().sum():
            raise RuntimeError("PyTorch backward check failed")
    packages = ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "torch", "tensorboard")
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "packages": {p: version(p) for p in packages},
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "xml_sha256": hashlib.sha256(G1_XML.read_bytes()).hexdigest(),
                "actuator_joint_order": [model.joint(int(j)).name for j in ids],
                "actuator_to_qpos": model.jnt_qposadr[ids].tolist(),
                "worlds": 2,
                "sim_time_s": 0.002,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

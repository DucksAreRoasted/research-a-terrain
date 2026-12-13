"""CPU checks of measurement noise, not optimization or simulation."""

import torch

from research_a.online.sensor_noise import calibration, exposure_keys, imu


def test_mount_is_a_rigid_rotation_and_reproducible():
    bias, rot = calibration(32, 108, "cpu")
    again = calibration(32, 108, "cpu")
    assert torch.equal(rot, again[1]) and torch.equal(bias, again[0])
    assert bias.abs().max() <= 0.005 and not torch.equal(bias[1], bias[0])
    torch.testing.assert_close(rot.mT @ rot, torch.eye(3).expand_as(rot))
    torch.testing.assert_close(rot.det(), torch.ones(32))


def test_reconstructed_frame_uses_identical_random_keys():
    rows = torch.tensor([22, 102, 1, 17])
    a = exposure_keys(rows, 43899, 413)
    b = exposure_keys(rows.flip(0), torch.full_like(rows, 43899), 413)
    assert torch.equal(a, b.flip(0))
    assert not torch.equal(a, exposure_keys(rows, 43900, 413))
    assert a.dtype == torch.int32 and a.is_contiguous()


def test_imu_only_changes_gravity_and_gyro_and_rng_is_restorable():
    frame = torch.zeros((8192, 96))
    frame[:, 2] = -1
    g = torch.Generator().manual_seed(10)
    before = g.get_state()
    noisy = imu(frame, g)
    g.set_state(before)
    assert torch.equal(noisy, imu(frame, g))
    assert torch.equal(noisy[:, 3:6], frame[:, 3:6])
    assert torch.equal(noisy[:, 9:], frame[:, 9:])
    torch.testing.assert_close(noisy[:, :3].norm(dim=-1), torch.ones(len(frame)))
    assert 0.0045 < noisy[:, 0].std() < 0.0055
    assert 0.009 < noisy[:, 6:9].std() < 0.011
    assert frame[:, 6:9].count_nonzero() == 0

import torch

from research_a.online.progress import Progress, Tracker, incline


def test_incline_inverts_clearance_along_time_not_lateral_axis():
    x = torch.zeros(5, 427)
    b = x[:, 299:374].view(5, 5, 15)
    b[:, :, 10:] = 1.0
    b[:, :, 1] = torch.arange(5) * 0.1
    b[:, :, 3] = torch.arange(5) * 0.035
    height = torch.zeros(5, 5, 5)
    height[0] = torch.arange(5)[:, None] * 0.055
    height[1] = torch.arange(5)[None, :] * 0.055
    height[2, 2:] = 0.23
    height[3] = height[0]
    b[3, :, 12] = 0
    height[4] = -height[0]
    b[:, :, 5:10] = (b[:, :, 3:4] - height) * 5
    torch.testing.assert_close(incline(x), torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))


class Encoder:
    def encode(self, h, mask, c, terrain):
        return torch.cat((h[:, 0], c, terrain), 1)


@torch.no_grad()
def test_reset_and_maneuver():
    m = Progress().eval()
    for p in m.parameters():
        p.zero_()
    for head in (m.need, m.amount):
        head.net[-1].bias.fill_(10)
    ctl = Tracker(m, 4, "cpu")
    cmd = torch.tensor(
        [[0.5, 0.1, 0.2], [0.5, 0.1, 0.2], [-0.4, 0.0, 0.0], [0.0, 0.2, 0.6]]
    )
    original = cmd.clone()

    def step(t):
        return ctl.step(
            t,
            Encoder(),
            torch.zeros(4, 96),
            cmd,
            torch.zeros(4, 275),
            torch.ones(4, 29),
            torch.ones(4, 2),
        )

    for i in range(5):
        torch.testing.assert_close(step(i), cmd)
    ref = step(5)
    assert (ref[:2, 0] > cmd[:2, 0]).all()
    torch.testing.assert_close(ref[2:], cmd[2:])
    torch.testing.assert_close(ref[:, 1:], cmd[:, 1:])
    ctl.reset(torch.tensor([True, False, False, False]))
    assert not ctl.hist.buffer[0].any() and ctl.hist.buffer[1].any()
    assert not ctl.hist.prev[0].any()
    for t in range(6, 11):
        ref = step(t)
    assert ref[0, 0] == cmd[0, 0] and ref[1, 0] > cmd[1, 0]
    torch.testing.assert_close(cmd, original)
    assert (ref[:, 0] - cmd[:, 0]).max() <= 0.120001


def test_upward_edge_needs_two_supported_tracks_at_the_same_time():
    from research_a.online.progress import upward_edge

    x = torch.zeros(6, 427)
    b = x[:, 299:374].view(6, 5, 15)
    b[:, :, 10:] = 1.0
    b[:, :, 1] = torch.arange(5) * 0.1
    b[:, :, 3] = torch.arange(5) * 0.035
    h = torch.zeros(6, 5, 5)
    h[0, 2:, :2] = 0.22
    h[1, 2:, :1] = 0.22
    h[2, 2:] = -0.22
    h[3] = torch.arange(5)[:, None] * 0.06
    h[4, 2:] = 0.22
    b[4, 1, 10:] = 0.0
    h[5] = torch.arange(5)[None, :] * 0.16
    b[:, :, 5:10] = (b[:, :, 3:4] - h) * 5
    assert upward_edge(x).tolist() == [True, False, False, False, False, False]

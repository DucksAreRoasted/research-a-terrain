import torch

from research_a.models.rollout import unpack
from research_a.online.actions import JointTargets
from research_a.online.course_reward import TerrainReward, touchdown_event
from research_a.online.env import flat_model
from research_a.online.policy import flat_returns
from research_a.online.terrain_course import CourseGeometry, TerrainCourse, course_specs
from research_a.online.tgi_flat import FlatReward


def test_event_cuts_only_continuation_and_keeps_successor_value_gradient():
    before = torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
    after = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    missing = torch.tensor([[0.4, 0.0], [1.0, 0.0], [0.3, 0.0]])
    event = touchdown_event(before, after, missing)
    assert event.tolist() == [True, False, False]
    rewards = [torch.ones(3, requires_grad=True) for _ in range(2)]
    values = [torch.zeros(3, requires_grad=True) for _ in range(3)]
    survival = [torch.ones(3)] * 2
    g, targets = flat_returns(rewards, survival, values, [event, ~event])
    plain, ordinary_targets = flat_returns(rewards, survival, values)
    torch.testing.assert_close(g[1:], plain[1:])
    torch.testing.assert_close(targets, ordinary_targets)
    g.sum().backward()
    torch.testing.assert_close(rewards[1].grad, torch.tensor([0.0, 0.99, 0.99]))
    torch.testing.assert_close(values[1].grad, torch.tensor([0.99, 0.0, 0.0]))


def test_course_reward_on_flat_and_overhanging_same_pose():
    atlas = TerrainCourse(course_specs("validation", [5]))
    model = flat_model()
    joints = JointTargets(model, "cpu", tgi_pose=True)
    geo = CourseGeometry(model, "cpu", atlas.lookup("cpu"))
    reward = TerrainReward(geo, joints)
    raw = torch.tensor(model.key("init_state").qpos, dtype=torch.float32)
    raw = torch.cat((raw, torch.zeros(35)))
    raw[7:36] = joints.default
    # Scan lateral translations of one posture across the launch platform boundary.
    raw = raw.repeat(101, 1)
    raw[:, 0] = 1.0
    raw[:, 1] = torch.linspace(3.99, 4.01, len(raw))
    state = unpack(raw)
    cmd = torch.tensor([[0.45, 0, 0.0]]).expand(len(raw), -1)
    contact = torch.tensor([[1.0, 0.0]]).expand(len(raw), -1)
    args = (cmd, contact, state[2], state[2], torch.zeros(len(raw), 2, 3))
    clean, missing = reward.score(state, *args)
    flat = FlatReward(geo, joints, impact=True)(state, *args)
    torch.testing.assert_close(clean, flat)
    assert missing.max() < 0.05
    foot, _ = geo.feet(state)
    raw[:, 1] += torch.linspace(-0.08, 0.08, len(raw)) - foot[:, 0, 1]
    raw.requires_grad_()
    edge, missing = reward.score(unpack(raw), *args)
    partial = (missing[:, 0] > 0.2) & (missing[:, 0] < 0.8)
    assert partial.any()
    assert (edge[partial] < clean[partial]).all()
    edge[partial].sum().backward()
    assert raw.grad[partial, 1].mean() > 0  # inward, toward solid ground


def test_fused_actor_preserves_initial_policy_and_can_condition_on_history():
    from research_a.online.low_step import StepActor
    from research_a.online.replay import HISTORY, FRAME

    torch.manual_seed(123)
    old = StepActor({"normalize": True})
    actor = StepActor({"normalize": True, "course_fused_actor": True})
    weights = {
        k: v
        for k, v in old.state_dict().items()
        if not k.startswith("terrain_residual")
    }
    weights["net.0.weight"] = torch.nn.functional.pad(weights["net.0.weight"], (0, 70))
    actor.load_state_dict(weights)
    h = torch.randn(2, HISTORY, FRAME)
    mask = torch.ones(2, HISTORY, dtype=torch.bool)
    cmd = torch.zeros(2, 3)
    terrain = torch.randn(1, 70).expand(2, -1)
    base = actor.mean(h, mask, cmd, terrain)
    torch.testing.assert_close(base, old.mean(h, mask, cmd, terrain))
    (base - 0.5).square().mean().backward()
    assert actor.net[0].weight.grad[:, -70:].abs().max() > 0
    torch.optim.SGD(actor.parameters(), lr=1.0).step()
    response = actor.mean(h, mask, cmd, terrain) - actor.mean(
        h, mask, cmd, torch.zeros_like(terrain)
    )
    assert (response[0] - response[1]).abs().max() > 1e-8

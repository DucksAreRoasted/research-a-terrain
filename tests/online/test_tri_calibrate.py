import numpy as np
import pytest
import torch

from research_a.models.rollout import unpack
from research_a.online.gpu_course_depth import GpuCourseDepth
from research_a.online.terrain_course import TerrainCourse, course_specs
from scripts.online.tri_instant import fixed_coordinates, fixed_query


def test_budget_and_future_label_isolation():
    pd = pytest.importorskip("pandas")
    from scripts.online.tri_calibrate import FEATURES, evaluate, fit, predict

    rng = np.random.default_rng(16)
    data = pd.DataFrame(rng.normal(size=(48, len(FEATURES))), columns=FEATURES)
    data["pulse"] = np.tile(np.arange(1, 5), 12)
    data["row"] = 1
    data["kind"] = "stairs"
    data["trial"] = np.repeat(np.arange(12), 4)
    data["tick"] = 150
    data["real"] = data.gain * 0.75
    for term in ("speed", "support", "hiking_edge"):
        data["sim_" + term] = data[term]
    model = fit(data.iloc[:16])
    with pytest.raises(ValueError, match="Only WM"):
        predict(model, data)
    x = evaluate(model, data.iloc[16:])
    y = evaluate(model, data.iloc[16:].assign(real=-10.0))
    np.testing.assert_array_equal(x.choice, y.choice)
    np.testing.assert_array_equal(x.score, y.score)
    assert (x[x.coverage == "0.5"].groupby("rule").selected.sum() == 4).all()
    assert np.all(x.loc[~x.selected, "actual"] == 0)
    with pytest.raises(ValueError, match="Invalid candidate"):
        evaluate(model, data.iloc[1:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA PSTM")
def test_independent_centers_and_disabled_fpm():
    device = "cuda:0"
    atlas = TerrainCourse(course_specs("validation", [2]))
    sensor = GpuCourseDepth(
        atlas,
        2,
        device,
        replay_capacity=0,
        query_layout="tgi",
        fpm_online=True,
        command=lambda s: torch.zeros_like(s[0]),
        center_policy=fixed_query,
    )

    class Surface:
        def read(self, refs, xy):
            return xy[:, :, 0], None

    sensor.surfaces = Surface()
    raw = torch.zeros((2, 71), device=device)
    raw[:, 3] = 1
    raw[:, 2] = 0.8
    sensor.predictor.net[-1].weight.zero_()
    sensor.predictor.net[-1].bias.copy_(raw.new_tensor([0.3, 0.11, 0.2, -0.11]))

    def scan():
        return sensor.features(unpack(raw), None)[0].view(2, 2, 51)

    fixed = scan()
    sensor.fpm_active.fill_(True)
    query = scan()
    sensor.center_policy = fixed_coordinates
    coord = scan()
    sensor.center_policy = None
    live = scan()
    assert not torch.equal(fixed[..., 2:], live[..., 2:])
    assert not torch.equal(fixed[..., :2], live[..., :2])
    assert torch.equal(fixed[..., 2:], query[..., 2:])
    assert torch.equal(live[..., :2], query[..., :2])
    assert torch.equal(fixed[..., :2], coord[..., :2])
    assert torch.equal(live[..., 2:], coord[..., 2:])
    sensor.center_policy = lambda s, c, p, n: (n, p)
    with pytest.raises(ValueError, match="preserve"):
        scan()


def test_pairwise_scores_and_budget_are_label_independent():
    pd = pytest.importorskip("pandas")
    from scripts.online.tri_calibrate import FEATURES
    from scripts.online.tri_pairwise import evaluate

    rng = np.random.default_rng(222)
    d = pd.DataFrame(rng.normal(size=(80, len(FEATURES))), columns=FEATURES)
    d["pulse"] = np.tile(np.arange(1, 5), 20)
    d["trial"] = np.repeat(np.arange(20), 4)
    d["row"] = np.repeat([1, 2], 40)
    d["tick"] = 150
    d["kind"] = "stairs"
    d["real"] = d.gain * 0.1
    train, test = d[:40], d[40:]
    actual = evaluate(train, test)
    scrambled = evaluate(train, test.assign(real=0))
    np.testing.assert_array_equal(actual.choice, scrambled.choice)
    for _, group in actual.groupby("coverage"):
        assert group.groupby("trial").selected.nunique().eq(1).all()
    with pytest.raises(ValueError, match="Overlapping"):
        evaluate(train, train)

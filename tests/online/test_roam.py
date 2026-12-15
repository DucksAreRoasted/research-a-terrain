import numpy as np

from scripts.online.roam_g1 import HEIGHT, WIDTH, X, Y, closest, make_map, wish, yaw_of


def test_controls():
    np.testing.assert_allclose(wish("WSADQE", 0.55), 0)
    np.testing.assert_allclose(wish("WQ", 0.75), [0.75, 0, 0.68])
    np.testing.assert_allclose(wish("SE", 0.75), [-0.30, 0, -0.68])
    np.testing.assert_allclose(wish("A", 0.45), [0, 0.30, 0])
    np.testing.assert_allclose(wish("D", 0.15), [0, -0.15, 0])
    np.testing.assert_allclose(np.linalg.norm(wish("WA", 0.25)), 0.25)
    c = np.sqrt(0.5)
    np.testing.assert_allclose(yaw_of([0, 0, 0, c, 0, 0, c]), np.pi / 2)


def test_map_lanes_and_roads():
    park = make_map()
    assert len(park.tiles) == len(X) * len(Y) + 1
    grid = np.zeros((int(WIDTH), int(HEIGHT)), dtype=int)
    for i, (x, y, _) in enumerate(park.origins[:-1].astype(int)):
        assert closest(x + 0.30, y + 4) == (i % 6, i // 6)
        grid[x : x + 8, y : y + 8] += 1
    for road in park.tiles[-1][0]:
        a, b = road.top[:, :2].min(axis=0).astype(int)
        c, d = road.top[:, :2].max(axis=0).astype(int)
        grid[a:c, b:d] += 1
    assert (grid == 1).all()


def test_overview_picking():
    from scripts.online.roam_view import map_scale, overview_tile

    for w, h in [(960, 600), (1360, 800), (1920, 1080)]:
        scale = map_scale(w, h)
        assert overview_tile(w / 2, h / 2, w, h) is None
        for level, x in enumerate(X):
            for lane, y in enumerate(Y):
                click = (
                    w / 2 + (HEIGHT / 2 - y - 4) * scale,
                    h / 2 + (WIDTH / 2 - x - 4) * scale,
                )
                assert overview_tile(*click, w, h) == (lane, level)


def test_interpolation_does_not_modify_physics():
    import mujoco as mj

    from scripts.online.roam_view import DisplayPose

    model = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".1"/></body></worldbody></mujoco>'
    )
    pose = DisplayPose(model)
    d = mj.MjData(model)
    pose.before_step(d)
    d.time = 0.02
    d.qpos[0] = 1
    d.qpos[3:7] = [0, 0, 0, 1]
    saved = d.qpos.copy()
    view = pose.sample(d, 0.5)
    np.testing.assert_allclose(view.qpos[0], 0.5)
    np.testing.assert_allclose(yaw_of(view.qpos), np.pi / 2)
    np.testing.assert_array_equal(d.qpos, saved)
    mj.mj_resetData(model, d)
    assert pose.sample(d, 0.5) is d


def test_drag_right_and_up_turns_right_and_up():
    from scripts.online.roam_view import orbit

    assert orbit(0, -20, 40, -30) == (-10, -14)
    assert orbit(0, -20, -40, 30) == (10, -26)
    assert orbit(90, -80, 0, 200) == (90, -85)


def test_hiking_boundaries_and_routes():
    from scripts.online.hiking_park import hiking_tile

    for tier in range(3):
        for lane in range(6):
            for part in hiking_tile(lane, tier):
                assert np.all(part.top[:, :2] >= -1e-8)
                assert np.all(part.top[:, :2] <= 8.000001)
                assert part.top[:, 2].min() > part.bottom
                assert np.all(np.ptp(part.top[:, :2], axis=0) > 0)
        stairs = hiking_tile(1, tier)
        assert stairs[2].top[0, 2] == (0.08, 0.16, 0.23)[tier]
        np.testing.assert_allclose(np.ptp(stairs[2].top[:, 0]), 0.30)

"""잡기 자세 계산(순수 numpy)과 MuJoCo 잡기 실행 검사."""
import numpy as np

from cv_physical_ai.pose_grasp import grasp as G
from cv_physical_ai.pose_grasp.transforms import make_T


def box_vertices(sx, sy, sz, n=4000, seed=0):
    """원점이 바닥 가운데인 상자 표면 점 (N, 3) [m]."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(-0.5, 0.5, (n, 3)) * [sx, sy, sz]
    ax = rng.integers(0, 3, n)
    p[np.arange(n), ax] = np.sign(p[np.arange(n), ax]) * np.array([sx, sy, sz])[ax] / 2
    p[:, 2] += sz / 2
    return p


def test_grasp_frame_is_rotation():
    for c in G.box_candidates(box_vertices(0.05, 0.10, 0.18)):
        R = c.T_obj_grasp[:3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(R), 1.0)


def test_box_candidates_close_on_narrow_side_only():
    cands = G.box_candidates(box_vertices(0.05, 0.10, 0.18))
    assert cands
    for c in cands:
        assert c.width <= G.MAX_WIDTH
        closing = np.abs(c.T_obj_grasp[:3, 1])
        assert np.argmax(closing) == 0  # 5 cm 축으로만 닫힌다 (10 cm, 18 cm는 그리퍼보다 넓음)
    top = next(c for c in cands if c.label == "+z/x")
    assert np.allclose(top.T_obj_grasp[:3, 2], [0, 0, -1])  # 위에서 아래로 다가감
    assert np.isclose(top.T_obj_grasp[2, 3], 0.18 - G.GRASP_DEPTH, atol=3e-3)


def test_choose_grasps_prefers_top_down_and_follows_pose():
    cands = G.box_candidates(box_vertices(0.05, 0.10, 0.18))
    yaw = np.radians(30)
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    T_base_obj = make_T(R, [0.5, 0.1, 0.0])
    opts = G.choose_grasps(cands, T_base_obj)
    T, c = opts[0]
    assert c.label == "+z/x"
    assert np.allclose(T[:3, 2], [0, 0, -1], atol=1e-9)
    # 닫히는 축은 물체 x축을 따라 30도 돌아가 있다 (두 손가락 대칭이라 부호는 상관없음)
    assert abs(abs(T[:3, 1] @ R[:, 0]) - 1) < 1e-9
    assert np.allclose(T[:3, 3], T_base_obj[:3, :3] @ c.T_obj_grasp[:3, 3] + T_base_obj[:3, 3])
    # 옆에서 잡기(접근축이 수평)는 기본 설정에서 빠진다
    assert all(np.degrees(np.arccos(-t[2, 2])) <= 40 for t, _ in opts)


def test_flip_about_approach_keeps_approach_and_center():
    T = make_T(np.eye(3), [0.1, 0.2, 0.3])
    F = G.flip_about_approach(T)
    assert np.allclose(F[:3, 2], T[:3, 2]) and np.allclose(F[:3, 3], T[:3, 3])
    assert np.allclose(F[:3, 1], -T[:3, 1])


def test_hand_from_grasp_backs_off_along_approach():
    T = make_T(np.eye(3), [0.5, 0.0, 0.2])  # 접근축 = +z
    H = G.hand_from_grasp(T, back_off=0.1)
    assert np.allclose(H[:3, 3], [0.5, 0.0, 0.2 - G.TCP_OFFSET - 0.1])


def test_grasp_with_true_pose_lifts_object(scene):
    """정답 자세로는 잡혀야 한다 (잡기 계획·실행 자체가 맞는지)."""
    from cv_physical_ai.pose_grasp.execute import FrankaGrasper

    grasper = FrankaGrasper(scene)
    active = scene.reset(1)
    obj = next(o for o in active if o.name == "004_sugar_box")
    d = scene.data
    T = make_T(d.xmat[obj.body_id].reshape(3, 3), d.xpos[obj.body_id])
    res = grasper.run(obj, G.object_candidates(obj.name, scene.body_frame_vertices(obj)), T)
    assert res.success, res
    # 잡는 동안 바꾼 물리 값(질량·그리퍼·시간 간격)이 원래대로 돌아와 다음 장면 배치가 같아야 한다
    before = [d.xpos[o.body_id].copy() for o in scene.reset(1)]
    after = [scene.data.xpos[o.body_id].copy() for o in scene.reset(1)]
    assert np.allclose(before, after)

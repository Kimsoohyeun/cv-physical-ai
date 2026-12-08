import numpy as np

from cv_physical_ai.pose_grasp.transforms import inv_T, look_at_xyaxes, make_T, quat_wxyz_to_R


def test_inv_T_roundtrip():
    rng = np.random.default_rng(0)
    q = rng.normal(size=4)
    T = make_T(quat_wxyz_to_R(q), rng.normal(size=3))
    np.testing.assert_allclose(T @ inv_T(T), np.eye(4), atol=1e-12)


def test_quat_identity_and_yaw():
    np.testing.assert_allclose(quat_wxyz_to_R([1, 0, 0, 0]), np.eye(3))
    R = quat_wxyz_to_R([np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)])  # z축 90도
    np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_look_at_axes_orthonormal():
    xy = look_at_xyaxes(np.array([1.0, 0, 0.7]), np.array([0.5, 0, 0]))
    x, y = xy[:3], xy[3:]
    assert abs(np.dot(x, y)) < 1e-12
    np.testing.assert_allclose([np.linalg.norm(x), np.linalg.norm(y)], [1, 1])

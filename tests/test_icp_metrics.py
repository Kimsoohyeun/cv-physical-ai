"""ICP와 오차 지표 단위 테스트 (MuJoCo·YCB 없이 도는 합성 점구름)."""
import numpy as np

from cv_physical_ai.pose_grasp import icp, metrics
from cv_physical_ai.pose_grasp import pointcloud as pc
from cv_physical_ai.pose_grasp.transforms import make_T, quat_wxyz_to_R, transform_points


def _box(n=4000, size=(0.16, 0.06, 0.21), seed=0):
    """상자 표면 점 (물체 좌표, 원점은 바닥 면 한쪽 모서리 근처: YCB처럼 중심이 아님)."""
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float) * size
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return pc.sample_surface(v, f, n, seed)


def test_kabsch_recovers_exact_transform():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(50, 3))
    T = make_T(quat_wxyz_to_R(rng.normal(size=4)), rng.normal(size=3))
    np.testing.assert_allclose(icp.kabsch(src, transform_points(T, src)), T, atol=1e-9)


def test_icp_converges_from_small_error_on_partial_view():
    model = _box()
    T_gt = make_T(quat_wxyz_to_R([0.9, 0.1, -0.2, 0.3]), [0.05, -0.02, 0.9])
    obs = transform_points(T_gt, model)
    obs = obs[obs[:, 2] < np.median(obs[:, 2])]  # 카메라 쪽 절반만 보인다
    th = np.deg2rad(15)
    dR = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    T0 = T_gt @ make_T(dR, [0.01, 0.015, -0.01])
    res = icp.icp(obs, model, T0, max_iter=100, max_corr_dist=0.05)
    assert metrics.add_s(model, T_gt, res.T_cam_obj) < 0.002
    assert metrics.rotation_error_deg(T_gt, res.T_cam_obj) < 2


def test_metrics_zero_for_identical_pose():
    model = _box()
    T = make_T(np.eye(3), [0, 0, 1])
    assert metrics.rotation_error_deg(T, T) < 1e-6
    assert metrics.add(model, T, T) == 0
    assert metrics.add_s(model, T, T) == 0
    assert metrics.center_error_mm(model, T, T) == 0


def test_adds_forgives_symmetric_flip_but_add_does_not():
    """상자를 중심 기준 180도 돌리면 겉모양이 같다: ADD-S ≈ 0, ADD와 회전 오차는 크다."""
    model = _box(n=20000)
    c = model.mean(0)
    flip = make_T(np.diag([-1.0, -1.0, 1.0]), c - np.diag([-1.0, -1.0, 1.0]) @ c)  # 중심 지나는 z축 180도
    T_gt = make_T(np.eye(3), [0, 0, 1])
    T_est = T_gt @ flip
    assert metrics.rotation_error_deg(T_gt, T_est) > 179
    assert metrics.add(model, T_gt, T_est) > 0.05
    assert metrics.add_s(model, T_gt, T_est) < 0.002
    assert metrics.center_error_mm(model, T_gt, T_est) < 1e-6


def test_voxel_downsample_and_outliers():
    rng = np.random.default_rng(0)
    pts = rng.random((5000, 3)) * 0.1
    ds = pc.voxel_downsample(pts, 0.01)
    assert len(ds) <= 1000 and len(ds) > 900
    noisy = np.vstack([ds, [[1.0, 1.0, 1.0]]])
    assert len(pc.remove_outliers(noisy)) == len(ds)


def test_upright_inits_count_and_orthonormal():
    model = _box()
    obs = transform_points(make_T(np.eye(3), [0, 0, 1]), model)
    inits = icp.upright_yaw_inits(obs, model, np.eye(4), n_yaw=12)
    assert len(inits) == 12
    for T in inits:
        np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)


def test_rotation_error_sym_ignores_spin_about_can_axis():
    T_gt = make_T(np.eye(3), [0.1, 0.0, 0.6])
    c, s = np.cos(np.radians(70)), np.sin(np.radians(70))
    spin_z = make_T(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), [0.1, 0.0, 0.6])
    tilt_x = make_T(np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), [0.1, 0.0, 0.6])
    assert metrics.rotation_error_deg(T_gt, spin_z) > 69
    assert metrics.rotation_error_sym_deg("005_tomato_soup_can", T_gt, spin_z) < 1e-4
    assert abs(metrics.rotation_error_sym_deg("005_tomato_soup_can", T_gt, tilt_x) - 70) < 1e-4
    assert abs(metrics.rotation_error_sym_deg("025_mug", T_gt, spin_z) - 70) < 1e-4

"""장면과 렌더링의 좌표 규칙을 확인한다. 여기가 틀리면 이후 모든 포즈 오차 숫자가 틀린다."""
import numpy as np
from scipy.spatial import cKDTree

from cv_physical_ai.pose_grasp import ycb
from cv_physical_ai.pose_grasp.dataset import load_frame, save_frame
from cv_physical_ai.pose_grasp.render import backproject
from cv_physical_ai.pose_grasp.transforms import inv_T, transform_points


def test_body_frame_equals_obj_file_frame(scene, scene_cfg):
    """MuJoCo 바디 좌표계 = YCB OBJ 파일 좌표계 (메시가 옮겨지지 않았다)."""
    for obj in scene.all_objects:
        v_file = ycb.load_obj_vertices(ycb.mesh_dir(scene_cfg.ycb_root, obj.name) / "textured.obj")
        v_mj = scene.body_frame_vertices(obj)
        np.testing.assert_allclose(v_mj.min(0), v_file.min(0), atol=1e-6)
        np.testing.assert_allclose(v_mj.max(0), v_file.max(0), atol=1e-6)


def test_same_seed_same_scene(scene):
    a = scene.reset(7)
    qa = scene.data.qpos.copy()
    b = scene.reset(7)
    assert [o.name for o in a] == [o.name for o in b]
    np.testing.assert_allclose(scene.data.qpos, qa, atol=1e-9)


def test_objects_rest_on_table(scene):
    for seed in range(5):
        for obj in scene.reset(seed):
            assert -0.01 < scene.data.xpos[obj.body_id][2] < 0.3, (seed, obj.name)


def test_backprojected_depth_lies_on_model(scene, renderer, scene_cfg):
    """깊이를 K로 역투영하고 정답 T_cam_obj의 역으로 옮기면 CAD 모델 표면에 붙어야 한다.

    K, 깊이 단위, MuJoCo→OpenCV 카메라 변환, 물체 좌표계가 모두 맞아야 통과한다.
    """
    for seed in range(3):
        scene.reset(seed)
        f = renderer.render()
        for k, obj in enumerate(scene.active, start=1):
            if f.visible_px[obj.name] < 200:
                continue
            pts_cam = backproject(f.depth, f.K, f.mask == k)
            pts_obj = transform_points(inv_T(f.T_cam_obj[obj.name]), pts_cam)
            model = ycb.load_obj_vertices(ycb.mesh_dir(scene_cfg.ycb_root, obj.name) / "textured.obj")
            dist, _ = cKDTree(model).query(pts_obj)
            assert np.median(dist) < 0.003, (seed, obj.name, np.median(dist))


def test_save_load_roundtrip(scene, renderer, tmp_path):
    active = scene.reset(1)
    f = renderer.render()
    d = save_frame(tmp_path, 1, f, [o.name for o in active])
    g = load_frame(d)
    np.testing.assert_array_equal(g["rgb"], f.rgb)
    np.testing.assert_array_equal(g["mask"], f.mask)
    assert np.abs(g["depth"] - f.depth).max() < 1e-4  # 0.1 mm 양자화
    np.testing.assert_allclose(g["objects"][0]["T_cam_obj"], f.T_cam_obj[active[0].name])

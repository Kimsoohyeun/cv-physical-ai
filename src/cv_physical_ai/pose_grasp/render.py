"""고정 카메라 RGB-D 렌더링과 정답(6D 포즈, 마스크, 내부값) 계산.

출력 형식
- rgb:   (H, W, 3) uint8, RGB 순서
- depth: (H, W) float32 [m], 카메라 z축 거리 (OpenCV 기준). 배경도 값이 있다(책상·바닥).
- mask:  (H, W) uint8, 0 = 배경, k = 활성 물체 k번 (1부터, scene.active 순서)
- K:     (3, 3) 카메라 내부값 [px]
- T_cam_obj: 물체(=YCB OBJ) 좌표계 → OpenCV 카메라 좌표계 4x4
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .scene import PoseGraspScene
from .transforms import MJ_TO_CV, inv_T, make_T


@dataclass
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    mask: np.ndarray
    K: np.ndarray
    T_world_cam: np.ndarray            # OpenCV 카메라 → 월드
    T_cam_obj: dict[str, np.ndarray]   # 물체 이름 → 4x4
    visible_px: dict[str, int]


def intrinsics(model: mujoco.MjModel, cam_id: int, width: int, height: int) -> np.ndarray:
    """MuJoCo 카메라의 수직 화각(fovy)으로 핀홀 내부값을 만든다. 정사각 픽셀, 주점은 이미지 중심."""
    fovy = np.deg2rad(model.cam_fovy[cam_id])
    f = 0.5 * height / np.tan(fovy / 2)
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])
    # 주점 (W-1)/2: 픽셀 중심 좌표 규칙(0번 픽셀 중심 = 0.0). test_render가 역투영으로 확인한다.


def camera_pose_cv(data: mujoco.MjData, cam_id: int) -> np.ndarray:
    """월드 기준 카메라 자세를 OpenCV 규칙(z 앞, y 아래)으로 돌려준다."""
    R_mj = data.cam_xmat[cam_id].reshape(3, 3)
    return make_T(R_mj @ MJ_TO_CV, data.cam_xpos[cam_id].copy())


class RGBDRenderer:
    def __init__(self, scene: PoseGraspScene):
        self.scene = scene
        cam = scene.cfg.camera
        self.width, self.height = cam["width"], cam["height"]
        m = scene.model
        m.vis.map.znear = cam.get("znear", 0.05) / m.stat.extent  # znear는 extent 비율로 저장된다
        self._r = mujoco.Renderer(m, self.height, self.width)

    def render(self) -> Frame:
        s, m, d = self.scene, self.scene.model, self.scene.data
        cid = s.camera_id
        r = self._r

        r.update_scene(d, camera=cid)
        rgb = r.render().copy()

        r.enable_depth_rendering()
        r.update_scene(d, camera=cid)
        depth = r.render().astype(np.float32)  # MuJoCo Renderer는 미터 단위 z 거리를 준다
        r.disable_depth_rendering()

        r.enable_segmentation_rendering()
        r.update_scene(d, camera=cid)
        seg = r.render()  # [..., 0] = 객체 id, [..., 1] = 객체 종류
        r.disable_segmentation_rendering()

        mask = np.zeros(seg.shape[:2], np.uint8)
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        visible = {}
        for k, obj in enumerate(s.active, start=1):
            px = is_geom & (seg[..., 0] == obj.geom_id)
            mask[px] = k
            visible[obj.name] = int(px.sum())

        T_world_cam = camera_pose_cv(d, cid)
        T_cam_world = inv_T(T_world_cam)
        T_cam_obj = {}
        for obj in s.active:
            T_world_obj = make_T(d.xmat[obj.body_id].reshape(3, 3), d.xpos[obj.body_id])
            T_cam_obj[obj.name] = T_cam_world @ T_world_obj

        return Frame(rgb, depth, mask, intrinsics(m, cid, self.width, self.height),
                     T_world_cam, T_cam_obj, visible)

    def close(self):
        self._r.close()


def backproject(depth: np.ndarray, K: np.ndarray, pixels_mask: np.ndarray) -> np.ndarray:
    """mask가 True인 픽셀의 깊이를 카메라 좌표 점 (N, 3) [m]로 역투영한다.

    X = (u - cx) * Z / fx,  Y = (v - cy) * Z / fy,  Z = depth
    """
    v, u = np.nonzero(pixels_mask)
    z = depth[v, u].astype(np.float64)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.column_stack([x, y, z])

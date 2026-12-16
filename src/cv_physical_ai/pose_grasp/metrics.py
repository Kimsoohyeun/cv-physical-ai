"""포즈 오차 지표. 모두 T_cam_obj (4x4) 두 개를 비교한다."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .transforms import transform_points


def rotation_error_deg(T_gt: np.ndarray, T_est: np.ndarray) -> float:
    """두 회전 사이 각도 = arccos((tr(R_gt^T R_est) − 1) / 2) [deg]."""
    R = T_gt[:3, :3].T @ T_est[:3, :3]
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


# 축 대칭 물체: 이 축을 중심으로 돌려도 모양이 같다 (YCB 메시 좌표계 기준, PCA로 확인한 긴 축).
SYMMETRY_AXIS = {"005_tomato_soup_can": np.array([0.0, 0.0, 1.0])}


def rotation_error_sym_deg(name: str, T_gt: np.ndarray, T_est: np.ndarray) -> float:
    """대칭을 고려한 회전 오차 [deg].

    축 대칭 물체(캔)는 축 둘레 회전을 틀려도 겉모양·잡는 법이 같으므로, 대칭 축 방향이
    얼마나 어긋났는지만 잰다. 대칭 축이 없는 물체는 rotation_error_deg와 같다.
    (캔 위아래 뒤집힘(180도)은 라벨·뚜껑이 달라 오차로 친다.)
    """
    axis = SYMMETRY_AXIS.get(name)
    if axis is None:
        return rotation_error_deg(T_gt, T_est)
    a, b = T_gt[:3, :3] @ axis, T_est[:3, :3] @ axis
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def translation_error_mm(T_gt: np.ndarray, T_est: np.ndarray) -> float:
    return float(np.linalg.norm(T_gt[:3, 3] - T_est[:3, 3]) * 1000)


def add(model_obj: np.ndarray, T_gt: np.ndarray, T_est: np.ndarray) -> float:
    """ADD [m]: 같은 모델 점을 두 포즈로 옮겼을 때 같은 점끼리 거리의 평균. 대칭 물체엔 너무 엄격하다."""
    a, b = transform_points(T_gt, model_obj), transform_points(T_est, model_obj)
    return float(np.linalg.norm(a - b, axis=1).mean())


def add_s(model_obj: np.ndarray, T_gt: np.ndarray, T_est: np.ndarray) -> float:
    """ADD-S [m]: 정답 포즈의 점마다 추정 포즈 점들 중 가장 가까운 점까지 거리의 평균.

    캔을 축으로 돌린 것처럼 겉모양이 같아지는 회전은 벌점이 거의 없다.
    """
    a, b = transform_points(T_gt, model_obj), transform_points(T_est, model_obj)
    d, _ = cKDTree(b).query(a)
    return float(d.mean())


def center_error_mm(model_obj: np.ndarray, T_gt: np.ndarray, T_est: np.ndarray) -> float:
    """모델 중심점의 위치 오차 [mm].

    YCB 좌표계 원점은 물체 중심이 아니라 한쪽에 치우쳐 있다. 그래서 상자를 180도 뒤집어 맞추면
    (겉모양은 같아도) 원점 위치 오차가 수 cm로 커 보인다. 중심점 오차가 "어디 있나"를 더 정직하게 보여 준다.
    """
    c = model_obj.mean(0, keepdims=True)
    return float(np.linalg.norm(transform_points(T_gt, c) - transform_points(T_est, c)) * 1000)


def adds_pass(adds_m: float, diameter_m: float, ratio: float = 0.1) -> bool:
    """ADD-S가 물체 지름의 ratio(기본 10%)보다 작으면 맞은 것으로 본다 (BOP/YCB-Video 관례)."""
    return adds_m < ratio * diameter_m

"""ICP(Iterative Closest Point)로 CAD 모델을 관측 점구름에 맞춰 T_cam_obj를 추정한다.

핵심 두 단계를 반복한다.
  (a) 짝 찾기: 관측 점마다 모델에서 가장 가까운 점 (관측 → 모델 방향. 카메라는 앞면만 본다)
  (b) 정렬: 짝들의 거리 제곱합을 최소로 하는 R, t를 SVD로 한 번에 구한다 (Kabsch)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .transforms import inv_T, make_T, transform_points


def kabsch(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """dst ≈ R @ src + t 를 최소제곱으로 만족하는 4x4 변환. src, dst는 같은 순서의 짝 (N, 3).

    1) 두 점들의 중심을 빼서 이동을 없앤다
    2) 공분산 H = src_c^T dst_c 를 SVD → R = V U^T
    3) det(R) < 0 이면 반사(거울상)라서 마지막 축 부호를 뒤집는다
    4) t = 중심_dst − R 중심_src
    """
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return make_T(R, cd - R @ cs)


@dataclass
class ICPResult:
    T_cam_obj: np.ndarray
    rmse: float          # 짝 거리의 RMS [m] (max_corr_dist 안쪽 짝만)
    inlier_ratio: float  # max_corr_dist 안쪽 짝의 비율
    iterations: int


def icp(obs_cam: np.ndarray, model_obj: np.ndarray, T_init: np.ndarray, *,
        model_tree: cKDTree | None = None, max_iter: int = 50, max_corr_dist: float = 0.02,
        tol: float = 1e-6) -> ICPResult:
    """점-점 ICP. obs_cam: 카메라 좌표 관측 (N, 3), model_obj: 물체 좌표 모델 점 (M, 3).

    짝 찾기는 관측 점을 물체 좌표로 옮겨서 모델 KD-tree(한 번만 만듦)에 질의한다.
    """
    tree = model_tree or cKDTree(model_obj)
    T = T_init.copy()
    prev = np.inf
    rmse, it = np.inf, 0
    for it in range(1, max_iter + 1):
        obs_obj = transform_points(inv_T(T), obs_cam)
        d, idx = tree.query(obs_obj)
        inl = d < max_corr_dist
        if inl.sum() < 10:
            break
        rmse = float(np.sqrt(np.mean(d[inl] ** 2)))
        # 모델 점(물체 좌표) → 관측 점(카메라 좌표)을 바로 맞추면 그 결과가 T_cam_obj
        T = kabsch(model_obj[idx[inl]], obs_cam[inl])
        if abs(prev - rmse) < tol:
            break
        prev = rmse
    # 마지막 T 기준으로 점수를 다시 잰다
    d, _ = tree.query(transform_points(inv_T(T), obs_cam))
    inl = d < max_corr_dist
    rmse = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else np.inf
    return ICPResult(T, rmse, float(inl.mean()), it)


def upright_yaw_inits(obs_cam: np.ndarray, model_obj: np.ndarray, T_world_cam: np.ndarray,
                      n_yaw: int = 12) -> list[np.ndarray]:
    """초기값 후보: 물체가 책상 위에 바로 서 있다고 가정(물체 z축 = 월드 위쪽)하고 yaw만 n_yaw개로 나눈다.

    위치는 "모델 중심이 관측 점 중심"에 오도록 둔다. 관측은 앞면뿐이라 중심이 카메라 쪽으로 치우치지만
    ICP가 몇 번 반복하면 바로잡힌다. 카메라 외부값(T_world_cam)은 캘리브레이션으로 안다고 가정한다.
    """
    R_cam_world = T_world_cam[:3, :3].T
    c_obs = obs_cam.mean(0)
    c_model = model_obj.mean(0)
    inits = []
    for yaw in np.linspace(0, 2 * np.pi, n_yaw, endpoint=False):
        cy, sy = np.cos(yaw), np.sin(yaw)
        R_world_obj = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
        R = R_cam_world @ R_world_obj
        inits.append(make_T(R, c_obs - R @ c_model))
    return inits


def estimate_pose(obs_cam: np.ndarray, model_obj: np.ndarray, T_world_cam: np.ndarray,
                  n_yaw: int = 12, **icp_kw) -> ICPResult:
    """여러 초기값으로 ICP를 돌려 가장 잘 맞는(inlier 비율 높고 rmse 낮은) 결과를 고른다."""
    tree = cKDTree(model_obj)
    best = None
    for T0 in upright_yaw_inits(obs_cam, model_obj, T_world_cam, n_yaw):
        r = icp(obs_cam, model_obj, T0, model_tree=tree, **icp_kw)
        if best is None or (r.inlier_ratio, -r.rmse) > (best.inlier_ratio, -best.rmse):
            best = r
    return best

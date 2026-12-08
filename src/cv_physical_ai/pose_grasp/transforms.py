"""4x4 동차 변환 도우미. 모두 float64 numpy 배열."""
from __future__ import annotations

import numpy as np

# MuJoCo 카메라는 -z를 바라보고 y가 위, OpenCV 카메라는 +z를 바라보고 y가 아래다.
# 두 좌표계는 x축 기준 180도 회전 관계: R_cv = R_mj @ diag(1, -1, -1)
MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """회전 R (3x3)과 이동 t (3,)로 4x4 변환을 만든다."""
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    """강체 변환의 역행렬 (R^T, -R^T t)."""
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    """MuJoCo 쿼터니언 (w, x, y, z) → 3x3 회전행렬."""
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(N, 3) 점들에 4x4 변환을 적용한다."""
    return pts @ T[:3, :3].T + T[:3, 3]


def look_at_xyaxes(pos: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """MuJoCo 카메라 xyaxes (6,)를 계산한다. 카메라가 pos에서 target을 바라본다."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(-f, x)  # MuJoCo 카메라: z = -f, y = z × x
    return np.concatenate([x, y])

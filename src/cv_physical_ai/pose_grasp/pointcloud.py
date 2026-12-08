"""점구름 도우미: OBJ 메시 읽기, 표면 샘플링, 다운샘플, 이상점 제거. 단위는 m."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def load_obj_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """OBJ의 꼭짓점 (N, 3) float64와 삼각형 (M, 3) int (0부터)를 읽는다."""
    verts, faces = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                for i in range(1, len(idx) - 1):  # 다각형은 부채꼴로 삼각형 분할
                    faces.append([idx[0], idx[i], idx[i + 1]])
    return np.asarray(verts, np.float64), np.asarray(faces, np.int64)


def sample_surface(verts: np.ndarray, faces: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """삼각형 넓이에 비례해 표면 위 점 n개를 고르게 뽑는다 (꼭짓점만 쓰면 촘촘한 곳에 몰린다)."""
    rng = np.random.default_rng(seed)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tri = rng.choice(len(faces), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)  # 삼각형 안 균일 샘플링 공식
    return (1 - s)[:, None] * a[tri] + (s * (1 - r2))[:, None] * b[tri] + (s * r2)[:, None] * c[tri]


def voxel_downsample(pts: np.ndarray, voxel: float) -> np.ndarray:
    """voxel [m] 크기 격자 칸마다 점들의 평균 하나만 남긴다."""
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv.ravel(), pts)
    return out / counts[:, None]


def remove_outliers(pts: np.ndarray, k: int = 8, std_ratio: float = 2.0) -> np.ndarray:
    """이웃 k개까지 평균 거리가 (전체 평균 + std_ratio × 표준편차)보다 먼 점을 버린다.

    물체 가장자리 픽셀은 depth가 뒤쪽 책상 값과 섞여 튀기 쉽다.
    """
    if len(pts) <= k:
        return pts
    d, _ = cKDTree(pts).query(pts, k=k + 1)
    mean_d = d[:, 1:].mean(axis=1)
    keep = mean_d < mean_d.mean() + std_ratio * mean_d.std()
    return pts[keep]


def diameter(pts: np.ndarray) -> float:
    """점들 사이 최대 거리 [m] (ADD-S 기준값). 볼록 껍질 대신 근사: 중심에서 먼 점 후보끼리 비교."""
    c = pts.mean(0)
    far = pts[np.argsort(np.linalg.norm(pts - c, axis=1))[-500:]]
    return float(np.max(np.linalg.norm(far[:, None] - far[None], axis=-1)))

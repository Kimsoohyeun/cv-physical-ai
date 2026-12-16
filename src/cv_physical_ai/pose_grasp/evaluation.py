"""포즈 추정 방법(ICP, FoundationPose, ...)을 같은 기준으로 채점하고 표로 만든다.

MuJoCo·torch에 의존하지 않는다 (FoundationPose Docker 컨테이너의 Python 3.8에서도 import 된다).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import metrics, ycb
from . import pointcloud as pc

MODEL_POINTS = 3000  # 지표 계산용 모델 표면 샘플 수 (모든 방법에 같은 점을 쓴다)


def load_metric_models(ycb_root, names) -> tuple[dict, dict]:
    """물체 이름 → (지표용 표면 점 (3000, 3), 지름 [m]). seed 0 고정이라 방법이 달라도 같은 점이다."""
    models, diam = {}, {}
    for n in names:
        v, f = pc.load_obj_mesh(ycb.mesh_dir(ycb_root, n) / "textured.obj")
        models[n] = pc.sample_surface(v, f, MODEL_POINTS, seed=0)
        diam[n] = pc.diameter(models[n])
    return models, diam


def add_depth_noise(depth: np.ndarray, sigma_mm: float, seed: int) -> np.ndarray:
    """depth [m]에 가우시안 노이즈 σ [mm]. 시드가 같으면 방법이 달라도 같은 노이즈가 들어간다."""
    if sigma_mm <= 0:
        return depth
    rng = np.random.default_rng(seed)
    return depth + rng.normal(0, sigma_mm / 1000, depth.shape).astype(np.float32)


def score(model: np.ndarray, diameter: float, T_gt: np.ndarray, T_est: np.ndarray) -> dict:
    """추정 1건의 지표 묶음. 길이는 mm, 각도는 deg."""
    adds = metrics.add_s(model, T_gt, T_est)
    return {
        "rot_err_deg": metrics.rotation_error_deg(T_gt, T_est),
        "center_err_mm": metrics.center_error_mm(model, T_gt, T_est),
        "add_mm": metrics.add(model, T_gt, T_est) * 1000,
        "adds_mm": adds * 1000,
        "diameter_mm": diameter * 1000,
        "adds_pass": bool(metrics.adds_pass(adds, diameter)),
    }


def summarize(rows: list[dict], title: str) -> str:
    """물체 × 노이즈별 표 (마크다운)."""
    lines = [f"# {title}", "",
             "ADD-S 통과 = 물체 지름의 10% 미만. 회전 오차·중심 오차는 중앙값.", "",
             ("| 물체 | 노이즈 σ (mm) | N | ADD-S 통과율 | ADD-S 중앙값 (mm) | 회전 오차 중앙값 (deg) "
              "| 회전 오차 10도 초과 | 중심 오차 중앙값 (mm) | 1건 시간 중앙값 (s) |"),
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    g = defaultdict(list)
    for r in rows:
        g[(r["object"], r["noise_mm"])].append(r)
        g[("전체", r["noise_mm"])].append(r)
    for (name, sigma), rs in sorted(g.items(), key=lambda kv: (kv[0][0] == "전체", kv[0][0], kv[0][1])):
        lines.append(_row(name, sigma, rs))
    return "\n".join(lines) + "\n"


def _row(name, sigma, rs) -> str:
    p = np.mean([r["adds_pass"] for r in rs]) * 100
    a, rot, cen, t = (np.median([r[k] for r in rs]) for k in ("adds_mm", "rot_err_deg", "center_err_mm", "time_s"))
    big = np.mean([r["rot_err_deg"] > 10 for r in rs]) * 100
    return (f"| {name} | {sigma:g} | {len(rs)} | {p:.0f}% | {a:.1f} | {rot:.1f} | {big:.0f}% "
            f"| {cen:.1f} | {t:.2f} |")


def compare(results: dict[str, list[dict]]) -> str:
    """방법 이름 → 결과 rows. 같은 (시드, 노이즈, 물체)만 골라 방법끼리 나란히 비교한다."""
    keyset = None
    for rows in results.values():
        k = {(r["seed"], r["noise_mm"], r["object"]) for r in rows}
        keyset = k if keyset is None else keyset & k
    lines = ["# 포즈 추정 방법 비교 (같은 장면·같은 노이즈만)", "",
             ("| 방법 | 노이즈 σ (mm) | N | ADD-S 통과율 | ADD-S 중앙값 (mm) | 회전 오차 중앙값 (deg) "
              "| 회전 오차 10도 초과 | 중심 오차 중앙값 (mm) | 1건 시간 중앙값 (s) |"),
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for method, rows in results.items():
        g = defaultdict(list)
        for r in rows:
            if (r["seed"], r["noise_mm"], r["object"]) in keyset:
                g[r["noise_mm"]].append(r)
        for sigma in sorted(g):
            lines.append(_row(method, sigma, g[sigma]))
    return "\n".join(lines) + "\n"

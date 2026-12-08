"""ICP 기준선 평가: 시드마다 장면을 렌더링하고, depth + 정답 마스크로 ICP 포즈를 추정해 정답과 비교한다.

사용 (저장소 루트):
  MUJOCO_GL=egl python scripts/eval_icp.py --seeds 0 100 --noise-mm 0 2 5
결과: results/project_a/icp_eval.jsonl (추정 1건 = 1줄), results/project_a/icp_summary.md
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from cv_physical_ai.pose_grasp import icp, metrics, ycb
from cv_physical_ai.pose_grasp import pointcloud as pc
from cv_physical_ai.pose_grasp.render import RGBDRenderer, backproject
from cv_physical_ai.pose_grasp.scene import PoseGraspScene, SceneConfig

ROOT = Path(__file__).resolve().parents[1]
VOXEL = 0.005        # 관측 다운샘플 5 mm
MODEL_POINTS = 3000  # 모델 표면 샘플 수


def add_depth_noise(depth: np.ndarray, sigma_mm: float, rng: np.random.Generator) -> np.ndarray:
    """깊이마다 가우시안 노이즈 σ [mm]. 실제 센서는 거리에 따라 커지지만 1차로는 고정 σ."""
    if sigma_mm <= 0:
        return depth
    return depth + rng.normal(0, sigma_mm / 1000, depth.shape).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pose_grasp_scene.yaml")
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 100], metavar=("START", "STOP"))
    ap.add_argument("--noise-mm", type=float, nargs="+", default=[0.0, 2.0, 5.0])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "project_a")
    ap.add_argument("--summary-only", action="store_true", help="평가 없이 기존 jsonl로 표만 다시 만든다")
    args = ap.parse_args()
    if args.summary_only:
        lines = (args.out / "icp_eval.jsonl").read_text(encoding="utf-8").splitlines()
        rows = [json.loads(x) for x in lines]
        (args.out / "icp_summary.md").write_text(summarize(rows, args), encoding="utf-8")
        print((args.out / "icp_summary.md").read_text(encoding="utf-8"))
        return

    cfg = SceneConfig.from_yaml(args.config, root=ROOT)
    scene = PoseGraspScene(cfg)
    renderer = RGBDRenderer(scene)
    models, diam = {}, {}
    for n in cfg.objects:
        v, f = pc.load_obj_mesh(ycb.mesh_dir(cfg.ycb_root, n) / "textured.obj")
        models[n] = pc.sample_surface(v, f, MODEL_POINTS, seed=0)
        diam[n] = pc.diameter(models[n])

    args.out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for seed in range(*args.seeds):
        active = scene.reset(seed)
        frame = renderer.render()
        for sigma in args.noise_mm:
            depth = add_depth_noise(frame.depth, sigma, np.random.default_rng(seed))
            for k, obj in enumerate(active, start=1):
                obs = backproject(depth, frame.K, frame.mask == k)
                obs = pc.remove_outliers(pc.voxel_downsample(obs, VOXEL))
                t = time.time()
                res = icp.estimate_pose(obs, models[obj.name], frame.T_world_cam)
                gt, est, m = frame.T_cam_obj[obj.name], res.T_cam_obj, models[obj.name]
                adds = metrics.add_s(m, gt, est)
                rows.append({
                    "seed": seed, "noise_mm": sigma, "object": obj.name,
                    "visible_px": frame.visible_px[obj.name], "obs_points": len(obs),
                    "rot_err_deg": metrics.rotation_error_deg(gt, est),
                    "center_err_mm": metrics.center_error_mm(m, gt, est),
                    "add_mm": metrics.add(m, gt, est) * 1000, "adds_mm": adds * 1000,
                    "diameter_mm": diam[obj.name] * 1000,
                    "adds_pass": metrics.adds_pass(adds, diam[obj.name]),
                    "icp_inlier_ratio": res.inlier_ratio, "icp_rmse_mm": res.rmse * 1000,
                    "time_s": time.time() - t,
                })
        print(f"seed {seed} 완료 ({time.time() - t0:.0f} s)", flush=True)
    renderer.close()

    with open(args.out / "icp_eval.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    (args.out / "icp_summary.md").write_text(summarize(rows, args), encoding="utf-8")
    print((args.out / "icp_summary.md").read_text(encoding="utf-8"))


def summarize(rows, args) -> str:
    lines = [f"# ICP 기준선 결과 (시드 {args.seeds[0]}~{args.seeds[1] - 1}, 정답 마스크, 5 mm 다운샘플)", "",
             "ADD-S 통과 = 물체 지름의 10% 미만. 회전 오차·중심 오차는 중앙값.", "",
             ("| 물체 | 노이즈 σ (mm) | N | ADD-S 통과율 | ADD-S 중앙값 (mm) | 회전 오차 중앙값 (deg) "
             "| 회전 오차 10도 초과 | 중심 오차 중앙값 (mm) |"),
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    g = defaultdict(list)
    for r in rows:
        g[(r["object"], r["noise_mm"])].append(r)
        g[("전체", r["noise_mm"])].append(r)
    for (name, sigma), rs in sorted(g.items(), key=lambda kv: (kv[0][0] == "전체", kv[0][0], kv[0][1])):
        p = np.mean([r["adds_pass"] for r in rs]) * 100
        a, rot, cen = (np.median([r[k] for r in rs]) for k in ("adds_mm", "rot_err_deg", "center_err_mm"))
        big = np.mean([r["rot_err_deg"] > 10 for r in rs]) * 100
        lines.append(f"| {name} | {sigma:g} | {len(rs)} | {p:.0f}% | {a:.1f} | {rot:.1f} | {big:.0f}% "
                     f"| {cen:.1f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

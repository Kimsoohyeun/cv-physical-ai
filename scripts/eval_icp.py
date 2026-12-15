"""ICP 기준선 평가: 시드마다 장면을 렌더링하고, depth + 정답 마스크로 ICP 포즈를 추정해 정답과 비교한다.

사용 (저장소 루트):
  MUJOCO_GL=egl python scripts/eval_icp.py --seeds 0 100 --noise-mm 0 2 5
  python scripts/eval_icp.py --scenes data/pose_scenes --seeds 0 100   # 저장된 장면으로 (FoundationPose와 같은 입력)
  python scripts/eval_icp.py --summary-only        # 기존 jsonl로 표만 다시
결과: results/project_a/icp_eval.jsonl (추정 1건 = 1줄), results/project_a/icp_summary.md
"""
import argparse
import json
import time
from pathlib import Path

from cv_physical_ai.pose_grasp import icp
from cv_physical_ai.pose_grasp import pointcloud as pc
from cv_physical_ai.pose_grasp.evaluation import (
    add_depth_noise,
    load_metric_models,
    score,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
VOXEL = 0.005  # 관측 다운샘플 5 mm
TITLE = "ICP 기준선 결과 (정답 마스크, 5 mm 다운샘플)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pose_grasp_scene.yaml")
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 100], metavar=("START", "STOP"))
    ap.add_argument("--noise-mm", type=float, nargs="+", default=[0.0, 2.0, 5.0])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "project_a")
    ap.add_argument("--scenes", type=Path, default=None,
                    help="저장된 장면 폴더(generate_pose_dataset.py 결과). 주면 렌더링 대신 이 파일을 읽는다")
    ap.add_argument("--summary-only", action="store_true", help="평가 없이 기존 jsonl로 표만 다시 만든다")
    args = ap.parse_args()
    out_jsonl, out_md = args.out / "icp_eval.jsonl", args.out / "icp_summary.md"
    if args.summary_only:
        rows = [json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").splitlines()]
        out_md.write_text(summarize(rows, TITLE), encoding="utf-8")
        print(out_md.read_text(encoding="utf-8"))
        return

    from cv_physical_ai.pose_grasp.render import backproject

    cfg = load_config(args)
    models, diam = load_metric_models(cfg.ycb_root, cfg.objects)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    for seed, frame in iter_frames(args, cfg):
        for sigma in args.noise_mm:
            depth = add_depth_noise(frame["depth"], sigma, seed)
            for o in frame["objects"]:
                name = o["name"]
                obs = backproject(depth, frame["K"], frame["mask"] == o["mask_id"])
                obs = pc.remove_outliers(pc.voxel_downsample(obs, VOXEL))
                t = time.time()
                res = icp.estimate_pose(obs, models[name], frame["T_world_cam"])
                elapsed = time.time() - t
                rows.append({
                    "method": "icp", "seed": seed, "noise_mm": sigma, "object": name,
                    "visible_px": o["visible_px"], "obs_points": len(obs),
                    **score(models[name], diam[name], o["T_cam_obj"], res.T_cam_obj),
                    "icp_inlier_ratio": res.inlier_ratio, "icp_rmse_mm": res.rmse * 1000,
                    "time_s": elapsed,
                    "T_est": res.T_cam_obj.tolist(),  # 그림(겹쳐 그리기)용
                })
        print(f"seed {seed} 완료 ({time.time() - t0:.0f} s)", flush=True)

    with open(out_jsonl, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    out_md.write_text(summarize(rows, TITLE), encoding="utf-8")
    print(out_md.read_text(encoding="utf-8"))


def load_config(args):
    from cv_physical_ai.pose_grasp.scene import SceneConfig

    return SceneConfig.from_yaml(args.config, root=ROOT)


def iter_frames(args, cfg):
    """(시드, 장면 dict)를 차례로 준다. --scenes가 있으면 파일에서, 없으면 MuJoCo로 바로 렌더링."""
    if args.scenes is not None:
        from cv_physical_ai.pose_grasp.dataset import load_frame

        for seed in range(*args.seeds):
            yield seed, load_frame(args.scenes / f"seed_{seed:04d}")
        return
    from cv_physical_ai.pose_grasp.render import RGBDRenderer
    from cv_physical_ai.pose_grasp.scene import PoseGraspScene

    scene = PoseGraspScene(cfg)
    renderer = RGBDRenderer(scene)
    for seed in range(*args.seeds):
        active = scene.reset(seed)
        f = renderer.render()
        yield seed, {
            "depth": f.depth, "K": f.K, "mask": f.mask, "T_world_cam": f.T_world_cam,
            "objects": [{"mask_id": k, "name": o.name, "T_cam_obj": f.T_cam_obj[o.name],
                         "visible_px": f.visible_px[o.name]} for k, o in enumerate(active, start=1)],
        }
    renderer.close()


if __name__ == "__main__":
    main()

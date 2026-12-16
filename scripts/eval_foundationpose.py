"""FoundationPose 평가: 저장된 장면(generate_pose_dataset.py 결과)을 읽어 포즈를 추정하고 ICP와 같은 기준으로 채점한다.

FoundationPose Docker 컨테이너 안에서 돌린다 (NVIDIA GPU 필요). MuJoCo는 필요 없다.
절차: docs/project_a/foundationpose_laptop.md

  cd ~/cv-physical-ai
  PYTHONPATH=src python scripts/eval_foundationpose.py --fp-dir ~/FoundationPose \\
      --scenes data/pose_scenes --seeds 0 1 --noise-mm 0          # 먼저 1장면 연기 시험
  PYTHONPATH=src python scripts/eval_foundationpose.py --fp-dir ~/FoundationPose \\
      --scenes data/pose_scenes --seeds 0 100 --noise-mm 0 2 5     # 본 평가 (중간에 끊겨도 이어서 돈다)
결과: results/project_a/foundationpose_eval.jsonl, foundationpose_summary.md, compare_summary.md
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cv_physical_ai.pose_grasp import ycb
from cv_physical_ai.pose_grasp.dataset import load_frame
from cv_physical_ai.pose_grasp.evaluation import (
    add_depth_noise,
    compare,
    load_metric_models,
    score,
    summarize,
)

TITLE = "FoundationPose 결과 (정답 마스크, 모델 기반, 가중치: 공개판)"
OBJECTS = list(ycb.DEFAULT_OBJECTS)


def load_done(path: Path) -> tuple[list, set]:
    if not path.exists():
        return [], set()
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return rows, {(r["seed"], r["noise_mm"], r["object"]) for r in rows}


def write_reports(out: Path, rows: list):
    (out / "foundationpose_summary.md").write_text(summarize(rows, TITLE), encoding="utf-8")
    icp_path = out / "icp_eval.jsonl"
    if icp_path.exists():
        icp_rows = [json.loads(x) for x in icp_path.read_text(encoding="utf-8").splitlines()]
        (out / "compare_summary.md").write_text(compare({"ICP": icp_rows, "FoundationPose": rows}),
                                                encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp-dir", type=Path, required=True, help="FoundationPose 저장소 경로 (weights/ 포함)")
    ap.add_argument("--scenes", type=Path, default=ROOT / "data" / "pose_scenes")
    ap.add_argument("--ycb-root", type=Path, default=ROOT / "data" / "ycb")
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 100], metavar=("START", "STOP"))
    ap.add_argument("--noise-mm", type=float, nargs="+", default=[0.0, 2.0, 5.0])
    ap.add_argument("--refine-iter", type=int, default=5, help="공식 run_demo.py 기본값 5")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "project_a")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    # 뒤에서 FoundationPose 폴더로 chdir 하므로, 상대 경로는 지금(현재 폴더 기준) 절대 경로로 바꿔 둔다.
    args.scenes, args.ycb_root, args.out = (p.resolve() for p in (args.scenes, args.ycb_root, args.out))
    args.out.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out / "foundationpose_eval.jsonl"
    rows, done = load_done(out_jsonl)
    if args.summary_only:
        write_reports(args.out, rows)
        print((args.out / "foundationpose_summary.md").read_text(encoding="utf-8"))
        return

    # FoundationPose 코드는 자기 폴더 기준 상대 경로(weights/ 등)를 쓰므로 그 폴더로 들어가서 import 한다
    fp_dir = args.fp_dir.resolve()
    os.chdir(fp_dir)
    sys.path.insert(0, str(fp_dir))
    import nvdiffrast.torch as dr
    import torch
    import trimesh
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor

    logging.getLogger().setLevel(logging.WARNING)  # FoundationPose 로그가 많다
    models, diam = load_metric_models(args.ycb_root, OBJECTS)
    meshes = {n: trimesh.load(str(ycb.mesh_dir(args.ycb_root, n) / "textured.obj")) for n in OBJECTS}

    glctx = dr.RasterizeCudaContext()
    m0 = meshes[OBJECTS[0]]
    est = FoundationPose(model_pts=m0.vertices, model_normals=m0.vertex_normals, mesh=m0,
                         scorer=ScorePredictor(), refiner=PoseRefinePredictor(), glctx=glctx,
                         debug=0, debug_dir="/tmp/fp_debug")
    current = OBJECTS[0]

    t0 = time.time()
    with open(out_jsonl, "a", encoding="utf-8") as f:
        for seed in range(*args.seeds):
            fr = load_frame(args.scenes / f"seed_{seed:04d}")
            for sigma in args.noise_mm:
                depth = add_depth_noise(fr["depth"], sigma, seed)  # ICP와 같은 시드 → 같은 노이즈
                for o in fr["objects"]:
                    name = o["name"]
                    if (seed, sigma, name) in done:
                        continue
                    if name != current:
                        m = meshes[name]
                        est.reset_object(model_pts=m.vertices, model_normals=m.vertex_normals, mesh=m)
                        current = name
                    mask = fr["mask"] == o["mask_id"]
                    torch.cuda.synchronize()
                    t = time.time()
                    T_est = est.register(K=fr["K"], rgb=fr["rgb"], depth=depth, ob_mask=mask,
                                         iteration=args.refine_iter)
                    torch.cuda.synchronize()
                    elapsed = time.time() - t
                    row = {
                        "method": "foundationpose", "seed": seed, "noise_mm": sigma, "object": name,
                        "visible_px": o["visible_px"],
                        **score(models[name], diam[name], o["T_cam_obj"], np.asarray(T_est)),
                        "time_s": elapsed,
                        "gpu_peak_mb": torch.cuda.max_memory_allocated() / 2**20,
                        "T_est": np.asarray(T_est).tolist(),  # 그림(겹쳐 그리기)용
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()  # 끊겨도 여기까지는 남는다
                    rows.append(row)
            print(f"seed {seed} 완료 ({time.time() - t0:.0f} s, GPU 최대 "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)

    write_reports(args.out, rows)
    print((args.out / "foundationpose_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

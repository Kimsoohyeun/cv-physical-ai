"""4주차: 추정 자세로 실제로 잡아 보고 성공률을 비교한다 (CPU, GPU 불필요).

  MUJOCO_GL=egl python scripts/eval_grasp.py --seeds 0 100

조건 (같은 장면·같은 물체마다 각각 처음 상태에서 다시 시작):
- gt: 정답 자세 (잡기 계획·실행 자체의 상한선)
- icp / foundationpose: 3주차에 저장한 추정 자세(T_est)를 그대로 쓴다. depth 노이즈 0 mm와 5 mm.
결과: results/project_a/grasp_eval.jsonl (건별), grasp_summary.md (표).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from cv_physical_ai.pose_grasp import grasp as G
from cv_physical_ai.pose_grasp import metrics
from cv_physical_ai.pose_grasp.execute import FrankaGrasper
from cv_physical_ai.pose_grasp.render import camera_pose_cv
from cv_physical_ai.pose_grasp.scene import PoseGraspScene, SceneConfig
from cv_physical_ai.pose_grasp.transforms import make_T

ROOT = Path(__file__).resolve().parents[1]
METHOD_LABEL = {"gt": "Ground-truth pose", "icp": "ICP", "foundationpose": "FoundationPose"}
OUTCOMES = ["success", "empty", "dropped", "blocked", "ik_fail", "no_candidate", "sim_error"]


def load_estimates(results: Path) -> dict:
    """(방법, 노이즈, 시드, 물체) → 3주차 row (T_est, 오차 포함)."""
    est = {}
    for method in ("icp", "foundationpose"):
        p = results / f"{method}_eval.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "T_est" in r:
                est[(method, r["noise_mm"], r["seed"], r["object"])] = r
    return est


def summarize(rows: list[dict]) -> str:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["noise_mm"])].append(r)
    order = sorted(groups, key=lambda k: (list(METHOD_LABEL).index(k[0]), k[1]))
    lines = [
        "# 4주차: 추정 자세로 잡기 (MuJoCo, Franka, 위에서 잡기)",
        "",
        "성공 = 15 cm 들어 올리고 1초 뒤 물체가 10 cm 이상 올라가 있음. 머그·머스터드는 잡기 실험에서 제외",
        "(`grasp.UNGRASPABLE` 참고). 실패 유형: empty = 손가락이 끝까지 닫힘(헛잡음), dropped = 잡았지만 못 들어 올림,",
        "blocked = 손이 들어갈 길이 이웃 물체·책상에 막혀 실행하지 않음, ik_fail = 팔이 닿지 않는 자세.",
        "",
        "| 조건 | 노이즈 σ (mm) | N | 성공률 | " + " | ".join(OUTCOMES[1:]) + " |",
        "| --- | --- | --- | --- | " + " | ".join("---" for _ in OUTCOMES[1:]) + " |",
    ]
    for k in order:
        rs = groups[k]
        n = len(rs)
        cnt = defaultdict(int)
        for r in rs:
            cnt[r["outcome"]] += 1
        noise = "-" if k[0] == "gt" else f"{k[1]:.0f}"
        lines.append(f"| {METHOD_LABEL[k[0]]} | {noise} | {n} | {cnt['success'] / n * 100:.0f}% | "
                     + " | ".join(str(cnt[o]) for o in OUTCOMES[1:]) + " |")
    # 물체별 (노이즈 0)
    objs = sorted({r["object"] for r in rows})
    lines += ["", "## 물체별 성공률 (노이즈 0 mm)", "",
              "| 물체 | " + " | ".join(METHOD_LABEL.values()) + " |",
              "| --- | " + " | ".join("---" for _ in METHOD_LABEL) + " |"]
    for o in objs:
        cells = []
        for m in METHOD_LABEL:
            rs = [r for r in rows if r["object"] == o and r["method"] == m and r["noise_mm"] == 0.0]
            cells.append(f"{np.mean([r['success'] for r in rs]) * 100:.0f}% ({len(rs)})" if rs else "-")
        lines.append(f"| {o} | " + " | ".join(cells) + " |")
    # 회전 오차 구간별 성공률 (추정 방법 전체)
    bins = [(0, 10), (10, 90), (90, 181)]
    lines += ["", "## 회전 오차(대칭 고려) 구간별 잡기 성공률 (ICP + FoundationPose, 노이즈 전체)", "",
              "| 회전 오차 | N | 성공률 |", "| --- | --- | --- |"]
    for lo, hi in bins:
        rs = [r for r in rows if r["method"] != "gt" and lo <= r["rot_sym_deg"] < hi]
        if rs:
            lines.append(f"| {lo}~{min(hi, 180)}° | {len(rs)} | {np.mean([r['success'] for r in rs]) * 100:.0f}% |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pose_grasp_scene.yaml")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "project_a")
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 100], metavar=("START", "STOP"))
    ap.add_argument("--noise-mm", type=float, nargs="+", default=[0.0, 5.0])
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    args.results = args.results.resolve()
    out_jsonl = args.results / "grasp_eval.jsonl"

    rows = ([json.loads(x) for x in out_jsonl.read_text(encoding="utf-8").splitlines()]
            if out_jsonl.exists() else [])
    if not args.summary_only:
        done = {(r["method"], r["noise_mm"], r["seed"], r["object"]) for r in rows}
        est = load_estimates(args.results)
        scene = PoseGraspScene(SceneConfig.from_yaml(args.config))
        grasper = FrankaGrasper(scene)
        cands = {o.name: G.object_candidates(o.name, scene.body_frame_vertices(o)) for o in scene.all_objects}
        conds = [("gt", 0.0)] + [(m, n) for m in ("icp", "foundationpose") for n in args.noise_mm]
        t0 = time.time()
        with out_jsonl.open("a", encoding="utf-8") as f:
            for seed in range(*args.seeds):
                active = scene.reset(seed)
                for k, obj in enumerate(active):
                    if obj.name in G.UNGRASPABLE:
                        continue
                    for method, noise in conds:
                        key = (method, noise, seed, obj.name)
                        if key in done:
                            continue
                        active = scene.reset(seed)  # 매번 처음 장면에서 시작
                        d = scene.data
                        T_gt = make_T(d.xmat[obj.body_id].reshape(3, 3), d.xpos[obj.body_id])
                        if method == "gt":
                            T_est, e = T_gt, None
                        else:
                            e = est.get((method, noise, seed, obj.name))
                            if e is None:
                                continue
                            T_est = camera_pose_cv(d, scene.camera_id) @ np.asarray(e["T_est"])
                        res = grasper.run(obj, cands[obj.name], T_est)
                        row = {
                            "method": method, "noise_mm": noise, "seed": seed, "object": obj.name,
                            "outcome": res.outcome, "success": res.success, "candidate": res.candidate,
                            "rise_m": res.rise_m, "tilt_deg": res.tilt_deg,
                            "rot_err_deg": metrics.rotation_error_deg(T_gt, T_est),
                            "rot_sym_deg": metrics.rotation_error_sym_deg(obj.name, T_gt, T_est),
                            "trans_err_mm": metrics.translation_error_mm(T_gt, T_est),
                            "adds_pass": e["adds_pass"] if e else True,
                        }
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        rows.append(row)
                print(f"seed {seed} done, {len(rows)} rows, {time.time() - t0:.0f} s", flush=True)
    (args.results / "grasp_summary.md").write_text(summarize(rows), encoding="utf-8")
    print((args.results / "grasp_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

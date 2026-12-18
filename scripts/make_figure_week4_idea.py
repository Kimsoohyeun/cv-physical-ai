"""4주차 설명 그림: 추정 포즈 → 잡기 자세 → 잡기 실행 흐름 + 실제 장면(시드 92)에 그리퍼를 겹친 예.

  python scripts/make_figure_week4_idea.py --scenes data/pose_scenes
그리퍼 위치는 설명용 대략값이다 (실제 실험의 잡기 자세는 grasp.py가 CAD에서 계산).
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from cv_physical_ai.pose_grasp.dataset import load_frame
from cv_physical_ai.pose_grasp.transforms import transform_points

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--scenes", type=Path, default=ROOT / "data" / "pose_scenes")
ap.add_argument("--out", type=Path, default=ROOT / "docs" / "images" / "project_a" / "week4_grasp_idea.png")
_args = ap.parse_args()
repo, scenes, out = ROOT, _args.scenes, _args.out
SEED = 92
# 물체 좌표계 기준 위에서 잡는 자세 (설명용 근사): 중심 [m], 닫히는 축, 벌림 폭 [m]
GRASPS = {
    "003_cracker_box": ((-0.013, -0.014, 0.200), (1, 0, 0), 0.072),
    "004_sugar_box": ((-0.007, -0.017, 0.165), (1, 0, 0), 0.049),
    "005_tomato_soup_can": ((-0.009, 0.084, 0.090), (1, 0, 0), 0.068),
    "006_mustard_bottle": ((-0.015, -0.023, 0.150), (0, 1, 0), 0.067),
    "010_potted_meat_can": ((-0.033, -0.027, 0.070), (0, 1, 0), 0.060),
    "025_mug": ((-0.064, 0.0175, 0.078), (1, 0, 0), 0.012),  # 손잡이 반대쪽 테두리 벽
}


def gripper_segments(name):
    c, a, w = (np.array(v, float) if i < 2 else v for i, v in enumerate(GRASPS[name]))
    z = np.array([0, 0, 1.0])
    h = w / 2 + 0.008
    tipL, tipR = c - a * h - z * 0.01, c + a * h - z * 0.01
    topL, topR = tipL + z * 0.05, tipR + z * 0.05
    mid = (topL + topR) / 2
    return [(tipL, topL), (tipR, topR), (topL, topR), (mid, mid + z * 0.05)]


def proj(T, p, K):
    q = transform_points(np.asarray(T), np.atleast_2d(p))
    return q[:, :2] / q[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


fr = load_frame(scenes / f"seed_{SEED:04d}")
rows = {}
for m in ("icp", "foundationpose"):
    for line in (repo / "results/project_a" / f"{m}_eval.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["seed"] == SEED and r["noise_mm"] == 0:
            rows[(m, r["object"])] = r

fig = plt.figure(figsize=(15, 9.2))
# --- 위: 흐름도 ---
ax = fig.add_axes([0, 0.6, 1, 0.4])
ax.set_xlim(0, 100), ax.set_ylim(0, 40), ax.axis("off")
steps = [
    ("1. Estimated pose", "T_cam_obj\n(ICP or FoundationPose,\nalready saved in week 3)", "#4C78A8"),
    ("2. Grasp on the object", "T_obj_grasp\nfixed per object from the CAD:\nwhere the fingers go", "#72B7B2"),
    ("3. Grasp for the robot", "T_base_grasp =\nT_base_cam · T_cam_obj · T_obj_grasp", "#54A24B"),
    ("4. Execute in MuJoCo", "approach 10 cm above → go down\n→ close fingers → lift 15 cm", "#F58518"),
    ("5. Success?", "object still in the hand\nafter lifting and holding 1 s", "#E45756"),
]
w, gap = 17.5, 2.6
for i, (title, body, col) in enumerate(steps):
    x = 1 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, 6), w, 28, boxstyle="round,pad=0.4,rounding_size=1.5", fc=col, ec="none", alpha=0.15))
    ax.add_patch(FancyBboxPatch((x, 27), w, 7, boxstyle="round,pad=0.4,rounding_size=1.5", fc=col, ec="none"))
    ax.text(x + w / 2, 30.5, title, ha="center", va="center", fontsize=12.5, color="white", weight="bold")
    ax.text(x + w / 2, 16, body, ha="center", va="center", fontsize=10.5, linespacing=1.5)
    if i < len(steps) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.5, 20), (x + w + gap - 0.3, 20), arrowstyle="-|>", mutation_scale=18, color="#444"))
ax.text(50, 1.5, "Same 100 scenes × 3 objects, three conditions for step 1: ground-truth pose / ICP / FoundationPose  →  compare grasp success rates",
        ha="center", fontsize=12, weight="bold")

# --- 아래: 시드 92에 그리퍼 겹치기 ---
K = fr["K"]
labels = [(None, "Ground-truth pose", "#2ECC40"), ("icp", "ICP pose", "#FF3CC8"), ("foundationpose", "FoundationPose pose", "#FF3CC8")]
uvs = np.vstack([proj(o["T_cam_obj"], [0, 0, 0.1], K) for o in fr["objects"]])
u0, v0 = uvs.min(0) - [110, 90]
u1, v1 = uvs.max(0) + [110, 120]
for i, (m, title, col) in enumerate(labels):
    a2 = fig.add_axes([0.01 + i * 0.33, 0.02, 0.31, 0.55])
    a2.imshow(fr["rgb"]), a2.set_xlim(u0, u1), a2.set_ylim(v1, v0), a2.axis("off")
    a2.set_title(title, fontsize=13)
    for o in fr["objects"]:
        name = o["name"]
        T = o["T_cam_obj"] if m is None else rows[(m, name)]["T_est"]
        for p, q in gripper_segments(name):
            (pu, pv), (qu, qv) = proj(T, np.vstack([p, q]), K)
            a2.plot([pu, qu], [pv, qv], color=col, lw=4, solid_capstyle="round")
        if m is not None:
            err = rows[(m, name)]["rot_err_deg"]
            gc = np.array(GRASPS[name][0]) * [1, 1, 0]
            cu, cv = proj(o["T_cam_obj"], gc, K)[0]
            a2.text(cu, cv + 22, f"rot err {err:.0f}°", ha="center", fontsize=10.5, color="white",
                    bbox={"boxstyle": "round", "fc": "black", "alpha": 0.75})
fig.text(0.5, 0.585, "Scene 92: where the gripper would go. A big rotation error does not always mean a failed grasp "
         "(sugar box flipped 180° about its long axis looks the same to the fingers). Week 4 measures this.",
         ha="center", fontsize=11, color="#333")
fig.savefig(out, dpi=100)
print(out)

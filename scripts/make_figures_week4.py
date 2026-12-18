"""4주차 그림: 잡기 성공률 비교, 회전 오차 대 성공률, 잡는 장면 GIF (포트폴리오용).

  MUJOCO_GL=egl python scripts/make_figures_week4.py

만드는 파일 (docs/images/project_a/):
- week4_grasp_success.png: 조건별 잡기 성공률과 실패 유형 (누적 막대).
- week4_rot_error_vs_success.png: 회전 오차(대칭 고려) 구간별 성공률 — "오차가 크면 잡기에 실패하는가".
- week4_grasp_icp_vs_fp.gif: 같은 장면에서 ICP 자세로 잡기(실패)와 FoundationPose 자세로 잡기(성공)를 나란히.
results/project_a/grasp_eval.jsonl (scripts/eval_grasp.py 결과)이 있어야 한다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from cv_physical_ai.pose_grasp import grasp as G
from cv_physical_ai.pose_grasp.execute import FrankaGrasper
from cv_physical_ai.pose_grasp.render import camera_pose_cv
from cv_physical_ai.pose_grasp.scene import PoseGraspScene, SceneConfig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "project_a"
CONDS = [("gt", 0.0, "True pose"), ("icp", 0.0, "ICP\nnoise 0 mm"), ("icp", 5.0, "ICP\nnoise 5 mm"),
         ("foundationpose", 0.0, "FoundationPose\nnoise 0 mm"), ("foundationpose", 5.0, "FoundationPose\nnoise 5 mm")]
FAIL = [("empty", "missed (fingers closed on nothing)", "#E45756"),
        ("dropped", "grabbed but not lifted", "#F58518"),
        ("blocked", "path blocked by a neighbor", "#B279A2"),
        ("ik_fail", "out of reach", "#9D755D"),
        ("no_candidate", "no top-down grasp for the estimated pose", "#FF9DA6"),
        ("sim_error", "simulation error", "#BAB0AC")]
FONT = font_manager.findfont("DejaVu Sans")


def load(results: Path) -> list[dict]:
    return [json.loads(x) for x in (results / "grasp_eval.jsonl").read_text(encoding="utf-8").splitlines()]


def success_chart(rows):
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(CONDS))
    bottom = np.zeros(len(CONDS))
    rates = []
    for i, (m, n, _) in enumerate(CONDS):
        rs = [r for r in rows if r["method"] == m and r["noise_mm"] == n]
        rates.append(np.mean([r["success"] for r in rs]) * 100)
    bars = ax.bar(x, rates, 0.6, color="#54A24B", label="success")
    ax.bar_label(bars, fmt="%.0f%%", label_type="center", color="white", fontsize=14, weight="bold")
    bottom += rates
    for key, label, col in FAIL:
        vals = []
        for m, n, _ in CONDS:
            rs = [r for r in rows if r["method"] == m and r["noise_mm"] == n]
            vals.append(np.mean([r["outcome"] == key for r in rs]) * 100)
        if max(vals) > 0:
            ax.bar(x, vals, 0.6, bottom=bottom, color=col, label=label)
            bottom += vals
    n_obj = len({(r["seed"], r["object"]) for r in rows})
    ax.set_xticks(x, [c[2] for c in CONDS], fontsize=11)
    ax.set_ylabel("share of grasps (%)", fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_title(f"Grasping with the estimated pose: Franka in MuJoCo ({n_obj} objects in 100 scenes)", fontsize=13)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "week4_grasp_success.png", dpi=110)
    plt.close(fig)


def error_vs_success(rows):
    bins = [(0, 10), (10, 90), (90, 181)]
    labels, rates, ns = [], [], []
    est = [r for r in rows if r["method"] != "gt"]
    for lo, hi in bins:
        rs = [r for r in est if lo <= r["rot_sym_deg"] < hi]
        if not rs:
            continue
        labels.append(f"{lo}–{min(hi, 180)}°")
        rates.append(np.mean([r["success"] for r in rs]) * 100)
        ns.append(len(rs))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars = ax.bar(labels, rates, 0.6, color="#4C78A8")
    for b, n in zip(bars, ns, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%\n(n={n})",
                ha="center", fontsize=10)
    ax.set_ylim(0, 115)
    ax.set_xlabel("rotation error of the pose estimate (symmetry-aware)", fontsize=12)
    ax.set_ylabel("grasp success (%)", fontsize=12)
    ax.set_title("Does a wrong rotation make the grasp fail?  (ICP + FoundationPose estimates)", fontsize=13)
    ax.text(0.0, -0.2, "Most errors above 90° are boxes flipped 180°: the two fingers see the same shape, "
            "so the grasp often still works.", transform=ax.transAxes, fontsize=10, color="#555555")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "week4_rot_error_vs_success.png", dpi=110)
    plt.close(fig)


def pick_case(rows):
    """노이즈 0에서 ICP는 실패, FoundationPose는 성공한 건 중 ICP 회전 오차가 가장 큰 것."""
    by = {(r["method"], r["noise_mm"], r["seed"], r["object"]): r for r in rows}
    best = None
    for (m, n, s, o), r in by.items():
        if m == "icp" and n == 0.0 and not r["success"] and r["outcome"] in ("empty", "dropped"):
            fp = by.get(("foundationpose", 0.0, s, o))
            if fp and fp["success"] and (best is None or r["rot_sym_deg"] > best[2]):
                best = (s, o, r["rot_sym_deg"])
    return best


def grasp_gif(args, rows):
    case = pick_case(rows)
    if case is None:
        print("ICP 실패 / FP 성공 사례가 없어 GIF를 건너뜀")
        return
    seed, name, _ = case
    est = {}
    for m in ("icp", "foundationpose"):
        for line in (args.results / f"{m}_eval.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["seed"] == seed and r["object"] == name and r["noise_mm"] == 0.0:
                est[m] = r
    scene = PoseGraspScene(SceneConfig.from_yaml(args.config))
    grasper = FrankaGrasper(scene)
    renderer = mujoco.Renderer(scene.model, 360, 480)
    cam = mujoco.MjvCamera()
    font = ImageFont.truetype(FONT, 20)
    panels = {}
    for m, label in (("icp", "ICP pose"), ("foundationpose", "FoundationPose pose")):
        active = scene.reset(seed)
        obj = next(o for o in active if o.name == name)
        d = scene.data
        p = d.xpos[obj.body_id]
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [p[0], p[1], 0.12]
        cam.distance, cam.azimuth, cam.elevation = 0.75, 200.0, -30.0
        frames = []

        def rec(frames=frames):
            renderer.update_scene(scene.data, cam)
            frames.append(renderer.render().copy())

        T = camera_pose_cv(d, scene.camera_id) @ np.asarray(est[m]["T_est"])
        res = grasper.run(obj, G.object_candidates(name, scene.body_frame_vertices(obj)), T,
                          record=rec, every=100)
        verdict = "SUCCESS" if res.success else "FAILED"
        imgs = []
        for i, f in enumerate(frames):
            im = Image.fromarray(f)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, im.width, 32], fill=(0, 0, 0))
            dr.text((8, 5), f"{label}  (rot err {est[m]['rot_err_deg']:.0f}°)", fill="white", font=font)
            if i >= len(frames) - 15:
                dr.text((im.width - 130, 5), verdict, font=font,
                        fill=(110, 255, 110) if res.success else (255, 90, 90))
            imgs.append(im)
        panels[m] = imgs
    n = min(len(v) for v in panels.values())
    out = []
    for i in range(n):
        a, b = panels["icp"][i], panels["foundationpose"][i]
        im = Image.new("RGB", (a.width * 2 + 6, a.height), "white")
        im.paste(a, (0, 0))
        im.paste(b, (a.width + 6, 0))
        out.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT))  # GIF 용량 줄이기
    out += [out[-1]] * 8  # 결과에서 잠깐 멈춤
    out[0].save(OUT / "week4_grasp_icp_vs_fp.gif", save_all=True, append_images=out[1:], duration=100, loop=0)
    renderer.close()
    print("gif case:", seed, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pose_grasp_scene.yaml")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "project_a")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load(args.results)
    success_chart(rows)
    error_vs_success(rows)
    grasp_gif(args, rows)
    print("saved week4_grasp_success.png, week4_rot_error_vs_success.png, week4_grasp_icp_vs_fp.gif")


if __name__ == "__main__":
    main()

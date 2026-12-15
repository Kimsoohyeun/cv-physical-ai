"""3주차 결과 그림: 저장된 장면 위에 ICP·FoundationPose 추정 포즈를 겹쳐 그린다 (포트폴리오용).

  python scripts/make_figures_week3.py --scenes data/pose_scenes --results results/project_a

만드는 파일 (docs/images/project_a/):
- week3_compare_seedXXXX.png: 정답(초록 윤곽) / ICP / FoundationPose 추정을 같은 장면에 겹친 3칸 그림.
  두 방법의 회전 오차 차이가 큰 장면을 자동으로 골라 4장.
- week3_compare.gif: 시드 0~19를 넘기며 보는 같은 3칸 그림 (1초에 1장).
- week3_rot_error_by_object.png: 물체별 "회전 10도 넘게 틀린 비율" 막대 (노이즈 0 mm).
결과 jsonl에 T_est(추정 4x4)가 있어야 한다. MuJoCo·GPU 없이 돈다.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

from cv_physical_ai.pose_grasp import pointcloud as pc
from cv_physical_ai.pose_grasp import ycb
from cv_physical_ai.pose_grasp.dataset import load_frame
from cv_physical_ai.pose_grasp.transforms import transform_points

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "project_a"
COLORS = {"gt": (40, 220, 90), "est": (255, 60, 200)}
METHODS = (("icp", "ICP"), ("foundationpose", "FoundationPose"))


def load_rows(results: Path) -> dict:
    """(방법, 시드, 노이즈, 물체) → row."""
    out = {}
    for method, _ in METHODS:
        p = results / f"{method}_eval.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "T_est" in r:
                out[(method, r["seed"], r["noise_mm"], r["object"])] = r
    return out


def project(T_cam_obj: np.ndarray, pts_obj: np.ndarray, K: np.ndarray) -> np.ndarray:
    p = transform_points(T_cam_obj, pts_obj)
    p = p[p[:, 2] > 0.05]
    uv = p[:, :2] / p[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv


def draw_panel(fr: dict, models: dict, rows: dict, method: str | None, title: str) -> Image.Image:
    """RGB를 어둡게 깔고, 물체마다 정답 윤곽(초록 점)과 추정 모델 점(분홍)을 찍는다."""
    img = Image.fromarray((fr["rgb"].astype(np.uint16) * 6 // 10).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for o in fr["objects"]:
        name, m = o["name"], models[o["name"]]
        if method is None:
            uv = project(o["T_cam_obj"], m, fr["K"])
            for u, v in uv[::2]:
                d.point((u, v), fill=COLORS["gt"])
            continue
        r = rows.get((method, fr["seed"], 0.0, name))
        if r is None:
            continue
        for u, v in project(np.array(r["T_est"]), m, fr["K"])[::2]:
            d.point((u, v), fill=COLORS["est"])
        u0, v0 = project(o["T_cam_obj"], m.mean(0, keepdims=True), fr["K"])[0]
        ok = r["adds_pass"] and r["rot_err_deg"] <= 10
        d.text((u0 - 30, v0 + 40), f"{r['rot_err_deg']:.0f} deg", fill=(120, 255, 120) if ok else (255, 90, 90))
    d.rectangle([0, 0, img.width, 22], fill=(0, 0, 0))
    d.text((6, 5), title, fill=(255, 255, 255))
    return img


def triptych(fr, models, rows) -> Image.Image:
    panels = [draw_panel(fr, models, rows, None, f"seed {fr['seed']}: ground truth (green)")]
    panels += [draw_panel(fr, models, rows, m, f"{label} estimate (pink), rotation error")
               for m, label in METHODS]
    w, h = panels[0].size
    out = Image.new("RGB", (w * 3, h))
    for i, p in enumerate(panels):
        out.paste(p, (i * w, 0))
    return out.resize((w * 3 * 2 // 3, h * 2 // 3))


def pick_interesting(rows: dict, n: int = 4) -> list[int]:
    """노이즈 0에서 두 방법의 회전 오차 차이가 가장 큰 시드 n개."""
    diff = defaultdict(float)
    for (method, seed, noise, obj), r in rows.items():
        if method == "icp" and noise == 0.0 and ("foundationpose", seed, 0.0, obj) in rows:
            fp = rows[("foundationpose", seed, 0.0, obj)]
            diff[seed] = max(diff[seed], abs(r["rot_err_deg"] - fp["rot_err_deg"]))
    return [s for s, _ in sorted(diff.items(), key=lambda kv: -kv[1])[:n]]


def bar_chart(rows: dict):
    names = list(ycb.DEFAULT_OBJECTS)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (method, label) in enumerate(METHODS):
        vals = []
        for n in names:
            rs = [r for (m, _, noise, o), r in rows.items() if m == method and noise == 0.0 and o == n]
            vals.append(np.mean([r["rot_err_deg"] > 10 for r in rs]) * 100 if rs else np.nan)
        ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=label)
    ax.set_xticks(x, [n.split("_", 1)[1].replace("_", " ") for n in names], rotation=15)
    ax.set_ylabel("rotation error > 10 deg (%)")
    n_scenes = len({s for (m, s, noise, _) in rows if noise == 0.0})
    ax.set_title(f"How often the rotation is wrong (noise 0 mm, ground-truth mask, {n_scenes} scenes)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "week3_rot_error_by_object.png", dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, default=ROOT / "data" / "pose_scenes")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "project_a")
    ap.add_argument("--ycb-root", type=Path, default=ROOT / "data" / "ycb")
    ap.add_argument("--gif-seeds", type=int, default=20)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.results)
    models = {}
    for n in ycb.DEFAULT_OBJECTS:
        v, f = pc.load_obj_mesh(ycb.mesh_dir(args.ycb_root, n) / "textured.obj")
        models[n] = pc.sample_surface(v, f, 1500, seed=0)

    saved = []
    for seed in pick_interesting(rows):
        p = OUT / f"week3_compare_seed{seed:04d}.png"
        triptych(load_frame(args.scenes / f"seed_{seed:04d}"), models, rows).save(p)
        saved.append(p.name)
    frames = [triptych(load_frame(args.scenes / f"seed_{s:04d}"), models, rows) for s in range(args.gif_seeds)]
    frames[0].save(OUT / "week3_compare.gif", save_all=True, append_images=frames[1:], duration=1000, loop=0)
    bar_chart(rows)
    print("saved", saved + ["week3_compare.gif", "week3_rot_error_by_object.png"])


if __name__ == "__main__":
    main()

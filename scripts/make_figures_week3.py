"""3주차 결과 그림: 저장된 장면 위에 ICP·FoundationPose 추정 포즈를 겹쳐 그린다 (포트폴리오용).

  python scripts/make_figures_week3.py --scenes data/pose_scenes --results results/project_a

만드는 파일 (docs/images/project_a/):
- week3_compare_seedXXXX.png: 정답(초록 윤곽) / ICP / FoundationPose 추정을 같은 장면에 겹친 3칸 그림.
  두 방법의 회전 오차 차이가 큰 장면을 자동으로 골라 4장.
- week3_compare.gif: 시드 0~19를 넘기며 보는 같은 3칸 그림 (1초에 1장).
- week3_rot_error_by_object.png: 물체별 "회전 10도 넘게 틀린 비율" 막대 (노이즈 0 mm).
  토마토 캔은 축 둘레로 대칭이라 회전 오차가 커도 표면은 맞을 수 있어 빗금으로 구분한다.
- week3_compare_metrics.png: 노이즈별 ADD-S / 물체별 ADD / 1건 시간 (두 방법 나란히).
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
from PIL import Image, ImageDraw, ImageFont

from cv_physical_ai.pose_grasp import pointcloud as pc
from cv_physical_ai.pose_grasp import ycb
from cv_physical_ai.pose_grasp.dataset import load_frame
from cv_physical_ai.pose_grasp.transforms import transform_points

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "project_a"
COLORS = {"gt": (40, 220, 90), "est": (255, 60, 200)}
METHODS = (("icp", "ICP"), ("foundationpose", "FoundationPose"))
BAR_COLORS = {"icp": "#257de0", "foundationpose": "#f47230"}  # 색각이상에서도 구분되는 두 색
SYMMETRIC = {"005_tomato_soup_can"}  # 축 둘레 회전을 depth·모양으로 구분할 수 없는 물체
CROP_MARGIN = 60   # 물체 영역 둘레 여백 [px]
LABEL_H = 24       # 패널 위 제목 띠 높이 [px]


def font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:  # 글꼴이 없으면 PIL 기본 글꼴 (작지만 동작한다)
        return ImageFont.load_default()


def crop_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    """물체가 있는 영역(마스크 > 0) 둘레로 잘라 물체를 크게 보이게 한다. (left, top, right, bottom) 픽셀."""
    v, u = np.nonzero(mask > 0)
    h, w = mask.shape
    return (max(int(u.min()) - CROP_MARGIN, 0), max(int(v.min()) - CROP_MARGIN - LABEL_H, 0),
            min(int(u.max()) + CROP_MARGIN, w), min(int(v.max()) + CROP_MARGIN, h))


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
        text = f"{r['rot_err_deg']:.0f}°" + (" (sym)" if name in SYMMETRIC else "")
        d.text((u0 - 20, v0 + 35), text, fill=(120, 255, 120) if ok else (255, 90, 90), font=font(15),
               stroke_width=2, stroke_fill=(0, 0, 0))
    img = img.crop(crop_box(fr["mask"]))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, LABEL_H], fill=(0, 0, 0))
    d.text((6, 4), title, fill=(255, 255, 255), font=font(14))
    return img


def triptych(fr, models, rows) -> Image.Image:
    panels = [draw_panel(fr, models, rows, None, f"seed {fr['seed']}: ground truth (green)")]
    panels += [draw_panel(fr, models, rows, m, f"{label} (pink), rot. error")
               for m, label in METHODS]
    w, h = panels[0].size
    out = Image.new("RGB", (w * 3 + 2 * GAP, h), (255, 255, 255))
    for i, p in enumerate(panels):
        out.paste(p, (i * (w + GAP), 0))
    return out


GAP = 4  # 패널 사이 흰 틈 [px]
GIF_SIZE = (1200, 380)  # 장면마다 잘린 크기가 달라서 GIF는 고정 크기 바탕에 맞춰 넣는다


def fit(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    img = img.copy()
    img.thumbnail(size, Image.LANCZOS)
    canvas = Image.new("RGB", size, (255, 255, 255))
    canvas.paste(img, ((size[0] - img.width) // 2, (size[1] - img.height) // 2))
    return canvas


def pick_interesting(rows: dict, n: int = 4) -> list[int]:
    """노이즈 0에서 두 방법의 회전 오차 차이가 가장 큰 시드 n개. 대칭 물체는 회전 오차가 의미 없어 뺀다."""
    diff = defaultdict(float)
    for (method, seed, noise, obj), r in rows.items():
        if obj in SYMMETRIC:
            continue
        if method == "icp" and noise == 0.0 and ("foundationpose", seed, 0.0, obj) in rows:
            fp = rows[("foundationpose", seed, 0.0, obj)]
            diff[seed] = max(diff[seed], abs(r["rot_err_deg"] - fp["rot_err_deg"]))
    return [s for s, _ in sorted(diff.items(), key=lambda kv: -kv[1])[:n]]


def bar_chart(rows: dict):
    names = list(ycb.DEFAULT_OBJECTS)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (method, label) in enumerate(METHODS):
        vals = []
        for n in names:
            rs = [r for (m, _, noise, o), r in rows.items() if m == method and noise == 0.0 and o == n]
            vals.append(np.mean([r["rot_err_deg"] > 10 for r in rs]) * 100 if rs else np.nan)
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.36, label=label, color=BAR_COLORS[method])
        for b, n in zip(bars, names):
            if n in SYMMETRIC:  # 대칭 물체는 빗금: "틀림"이 아니라 구분 불가
                b.set_hatch("///")
                b.set_edgecolor("white")
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, padding=2, color="#444444")
    ax.set_xticks(x, [n.split("_", 1)[1].replace("_", " ") + (" *" if n in SYMMETRIC else "")
                      for n in names], rotation=15)
    ax.set_ylabel("rotation error > 10° (%)")
    n_scenes = len({s for (m, s, noise, _) in rows if noise == 0.0})
    ax.set_title(f"How often the rotation is wrong (noise 0 mm, ground-truth mask, {n_scenes} scenes)", fontsize=11)
    ax.text(0.0, -0.3, "* rotationally symmetric: spinning it about its axis looks identical, "
            "so a large rotation error there is not a grasp failure.",
            transform=ax.transAxes, fontsize=8, color="#666666")
    ax.legend(frameon=False)
    style(ax)
    plt.tight_layout()
    plt.savefig(OUT / "week3_rot_error_by_object.png", dpi=150)
    plt.close(fig)


def style(ax):
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def metrics_chart(rows: dict):
    """한 축에 한 지표만 (이중 축 없음). 막대 = 중앙값."""
    by = defaultdict(list)  # (방법, 노이즈, 물체) → rows
    for (m, _, noise, o), r in rows.items():
        by[(m, noise, o)].append(r)
    noises = sorted({k[1] for k in by})
    names = list(ycb.DEFAULT_OBJECTS)

    def med(method, key, noise=None, obj=None):
        vals = [r[key] for (m, n, o), rs in by.items() for r in rs
                if m == method and (noise is None or n == noise) and (obj is None or o == obj)]
        return float(np.median(vals)) if vals else np.nan

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 2.2, 1]})
    w = 0.38

    def bars(ax, labels, getter, fmt):
        x = np.arange(len(labels))
        for i, (m, label) in enumerate(METHODS):
            b = ax.bar(x + (i - 0.5) * w, [getter(m, lab) for lab in labels], w * 0.95,
                       color=BAR_COLORS[m], label=label)
            ax.bar_label(b, fmt=fmt, fontsize=7, padding=1, color="#444444")
        ax.set_xticks(x)
        style(ax)

    bars(axes[0], noises, lambda m, n: med(m, "adds_mm", noise=n), "%.1f")
    axes[0].set_xticklabels([f"{n:g}" for n in noises])
    axes[0].set_xlabel("depth noise σ (mm)")
    axes[0].set_ylabel("median ADD-S (mm)  ↓ better")
    axes[0].set_title("Surface fit (symmetry forgiven)", fontsize=10)

    mid = noises[len(noises) // 2]
    bars(axes[1], names, lambda m, o: med(m, "add_mm", noise=mid, obj=o), "%.1f")
    axes[1].set_xticklabels([o.split("_", 1)[1].replace("_", "\n") + (" *" if o in SYMMETRIC else "")
                             for o in names], fontsize=8)
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1].set_yticks([0.5, 1, 2, 5])
    axes[1].set_ylabel("median ADD (mm, log)  ↓ better")
    axes[1].set_title(f"Full pose per object, σ = {mid:g} mm (symmetry NOT forgiven; * symmetric)", fontsize=10)

    bars(axes[2], noises, lambda m, n: med(m, "time_s", noise=n), "%.2f")
    axes[2].set_xticklabels([f"{n:g}" for n in noises])
    axes[2].set_xlabel("depth noise σ (mm)")
    axes[2].set_ylabel("median time per estimate (s)")
    axes[2].set_title("Speed (ICP: CPU, FP: RTX 4070 Laptop)", fontsize=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    n = sum(len(rs) for (m, noise, _), rs in by.items() if m == "icp" and noise == noises[0])
    fig.suptitle(f"ICP vs FoundationPose on the same {n} object instances (ground-truth masks, MuJoCo + YCB)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "week3_compare_metrics.png", dpi=150)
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
    frames = [fit(triptych(load_frame(args.scenes / f"seed_{s:04d}"), models, rows), GIF_SIZE)
              for s in range(args.gif_seeds)]
    frames[0].save(OUT / "week3_compare.gif", save_all=True, append_images=frames[1:], duration=1000, loop=0)
    bar_chart(rows)
    metrics_chart(rows)
    print("saved", saved + ["week3_compare.gif", "week3_rot_error_by_object.png", "week3_compare_metrics.png"])


if __name__ == "__main__":
    main()

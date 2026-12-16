"""3주차 결과 그림: 저장된 장면 위에 ICP·FoundationPose 추정 포즈를 겹쳐 그린다 (포트폴리오용).

  python scripts/make_figures_week3.py --scenes data/pose_scenes --results results/project_a

만드는 파일 (docs/images/project_a/):
- week3_compare_seedXXXX.png: 정답(초록) / ICP / FoundationPose 추정(분홍)을 물체 주변만 확대해 겹친 3칸 그림.
  두 방법의 회전 오차 차이가 큰 장면을 자동으로 골라 4장.
- week3_compare.gif: 장면 20개를 넘기며 보는 같은 3칸 그림.
- week3_rot_error_by_object.png: 물체별 "회전 10도 넘게 틀린 비율" 막대 (노이즈 0 mm).
- week3_accuracy_vs_speed.png: 방법·노이즈별 정확도(회전 10도 초과 비율)와 물체 1개당 시간.
회전 오차는 대칭을 고려한다: 둥근 캔은 자기 축 둘레로 돌아간 것을 오차로 치지 않는다 (metrics.rotation_error_sym_deg).
결과 jsonl에 T_est(추정 4x4)가 있어야 한다. MuJoCo·GPU 없이 돈다.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from cv_physical_ai.pose_grasp import metrics, ycb
from cv_physical_ai.pose_grasp import pointcloud as pc
from cv_physical_ai.pose_grasp.dataset import load_frame
from cv_physical_ai.pose_grasp.transforms import transform_points

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "project_a"
COLORS = {"gt": (40, 220, 90), "est": (255, 60, 200)}
METHODS = (("icp", "ICP"), ("foundationpose", "FoundationPose"))
BAR_COLORS = {"icp": "#4C78A8", "foundationpose": "#F58518"}
FONT_PATH = font_manager.findfont("DejaVu Sans")
PANEL_H = 420  # 확대한 한 칸의 높이 [px]
HEADER_H = 40


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size)


def load_rows(results: Path, gt_T: dict) -> dict:
    """(방법, 시드, 노이즈, 물체) → row. row에 대칭 고려 회전 오차 rot_sym_deg를 붙인다."""
    out = {}
    for method, _ in METHODS:
        p = results / f"{method}_eval.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "T_est" not in r:
                continue
            T_gt = gt_T.get((r["seed"], r["object"]))
            r["rot_sym_deg"] = (metrics.rotation_error_sym_deg(r["object"], T_gt, np.array(r["T_est"]))
                                if T_gt is not None else r["rot_err_deg"])
            out[(method, r["seed"], r["noise_mm"], r["object"])] = r
    return out


def project(T_cam_obj: np.ndarray, pts_obj: np.ndarray, K: np.ndarray) -> np.ndarray:
    p = transform_points(np.asarray(T_cam_obj), pts_obj)
    p = p[p[:, 2] > 0.05]
    return p[:, :2] / p[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def crop_box(fr: dict, models: dict, margin: int = 45) -> tuple[int, int, int, int]:
    """모든 물체(정답 위치)가 들어가는 영역 + 여백. 가로:세로 = 4:3으로 맞춘다."""
    uv = np.vstack([project(o["T_cam_obj"], models[o["name"]], fr["K"]) for o in fr["objects"]])
    (u0, v0), (u1, v1) = uv.min(0) - margin, uv.max(0) + margin
    cu, cv, w, h = (u0 + u1) / 2, (v0 + v1) / 2, u1 - u0, v1 - v0
    w, h = max(w, h * 4 / 3), max(h, w * 3 / 4)
    H, W = fr["rgb"].shape[:2]
    w, h = min(w, W), min(h, H)
    u0, v0 = np.clip(cu - w / 2, 0, W - w), np.clip(cv - h / 2, 0, H - h)
    return int(u0), int(v0), int(u0 + w), int(v0 + h)


def draw_panel(fr: dict, models: dict, rows: dict, method: str | None, title: str, box) -> Image.Image:
    """물체 주변만 잘라 확대한 뒤, 정답(초록) 또는 추정(분홍) 모델 점과 회전 오차를 그린다."""
    u0, v0, u1, v1 = box
    scale = PANEL_H / (v1 - v0)
    W = round((u1 - u0) * scale)
    base = Image.fromarray((fr["rgb"].astype(np.uint16) * 6 // 10).astype(np.uint8))
    img = base.crop(box).resize((W, PANEL_H), Image.BICUBIC)
    d = ImageDraw.Draw(img)
    to_px = lambda uv: (uv - [u0, v0]) * scale
    labels = []
    for o in fr["objects"]:
        name, m = o["name"], models[o["name"]]
        if method is None:
            T, color = o["T_cam_obj"], COLORS["gt"]
        else:
            r = rows.get((method, fr["seed"], 0.0, name))
            if r is None:
                continue
            T, color = r["T_est"], COLORS["est"]
            ok = r["adds_pass"] and r["rot_sym_deg"] <= 10
            c = to_px(project(o["T_cam_obj"], m.mean(0, keepdims=True), fr["K"]))[0]
            labels.append((c, f"{r['rot_sym_deg']:.0f}°", (110, 255, 110) if ok else (255, 80, 80)))
        for u, v in to_px(project(T, m, fr["K"]))[::2]:
            d.rectangle([u - 1, v - 1, u + 1, v + 1], fill=color)
    f = font(26)
    for (u, v), text, color in labels:
        tw = d.textlength(text, font=f)
        x, y = u - tw / 2, v - 13
        d.rounded_rectangle([x - 6, y - 3, x + tw + 6, y + 31], 6, fill=(0, 0, 0))
        d.text((x, y), text, fill=color, font=f)
    out = Image.new("RGB", (W, PANEL_H + HEADER_H), (0, 0, 0))
    out.paste(img, (0, HEADER_H))
    ImageDraw.Draw(out).text((10, 7), title, fill=(255, 255, 255), font=font(22))
    return out


def triptych(fr, models, rows) -> Image.Image:
    box = crop_box(fr, models)
    panels = [draw_panel(fr, models, rows, None, f"Scene {fr['seed']}: ground truth", box)]
    panels += [draw_panel(fr, models, rows, m, f"{label} estimate", box) for m, label in METHODS]
    w, h = panels[0].size
    gap = 6
    out = Image.new("RGB", (w * 3 + gap * 2, h), (255, 255, 255))
    for i, p in enumerate(panels):
        out.paste(p, (i * (w + gap), 0))
    return out


def pick_interesting(rows: dict, n: int = 4) -> list[int]:
    """노이즈 0에서 두 방법의 (대칭 고려) 회전 오차 차이가 가장 큰 시드 n개."""
    diff = defaultdict(float)
    for (method, seed, noise, obj), r in rows.items():
        if method == "icp" and noise == 0.0 and ("foundationpose", seed, 0.0, obj) in rows:
            fp = rows[("foundationpose", seed, 0.0, obj)]
            diff[seed] = max(diff[seed], abs(r["rot_sym_deg"] - fp["rot_sym_deg"]))
    return [s for s, _ in sorted(diff.items(), key=lambda kv: -kv[1])[:n]]


def bar_chart(rows: dict):
    names = list(ycb.DEFAULT_OBJECTS)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (method, label) in enumerate(METHODS):
        vals = []
        for n in names:
            rs = [r for (m, _, noise, o), r in rows.items() if m == method and noise == 0.0 and o == n]
            vals.append(np.mean([r["rot_sym_deg"] > 10 for r in rs]) * 100 if rs else np.nan)
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.36, label=label, color=BAR_COLORS[method])
        ax.bar_label(bars, fmt="%.0f%%", fontsize=11, padding=2)
    ax.set_xticks(x, [n.split("_", 1)[1].replace("_", " ") for n in names], fontsize=12)
    ax.set_ylabel("rotation error > 10° (%)", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    n_scenes = len({s for (_, s, noise, _) in rows if noise == 0.0})
    ax.set_title(f"How often the estimated rotation is off by more than 10°  ({n_scenes} scenes, no depth noise)",
                 fontsize=13)
    ax.text(0.0, -0.17, "Tomato soup can is round: spinning it about its own axis is not counted as an error.",
            transform=ax.transAxes, fontsize=10, color="#555555")
    ax.legend(fontsize=12, frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / "week3_rot_error_by_object.png", dpi=110)
    plt.close(fig)


def accuracy_speed_chart(rows: dict):
    """방법·노이즈별: x = 물체 1개당 시간, y = 회전 10도 초과 비율 (대칭 고려)."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for method, label in METHODS:
        pts = []
        for noise in (0.0, 2.0, 5.0):
            rs = [r for (m, _, n, _), r in rows.items() if m == method and n == noise]
            if rs:
                pts.append((np.median([r["time_s"] for r in rs]),
                            np.mean([r["rot_sym_deg"] > 10 for r in rs]) * 100, noise))
        if not pts:
            continue
        t, y, nz = map(np.array, zip(*pts))
        ax.plot(t, y, "o-", color=BAR_COLORS[method], label=label, markersize=9)
        if np.ptp(y) < 3:  # 노이즈를 바꿔도 거의 같으면 라벨 하나로 (겹침 방지)
            ax.annotate(f"noise {nz.min():.0f}–{nz.max():.0f} mm: all {y.mean():.0f}%", (t.mean(), y.mean()),
                        textcoords="offset points", xytext=(0, 14), ha="center", fontsize=10)
        else:
            for ti, yi, ni in zip(t, y, nz):
                ax.annotate(f"noise {ni:.0f} mm", (ti, yi), textcoords="offset points", xytext=(10, -4),
                            fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(0.15, 8)
    ax.set_xticks([0.2, 0.5, 1, 2, 5], ["0.2", "0.5", "1", "2", "5"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(-2, max(45, ax.get_ylim()[1]))
    ax.set_xlabel("time per object (s, log scale)", fontsize=12)
    ax.set_ylabel("rotation error > 10° (%)", fontsize=12)
    ax.set_title("Accuracy vs speed  (lower-left is better)", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=12, frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / "week3_accuracy_vs_speed.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=Path, default=ROOT / "data" / "pose_scenes")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "project_a")
    ap.add_argument("--ycb-root", type=Path, default=ROOT / "data" / "ycb")
    ap.add_argument("--gif-seeds", type=int, default=20)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(p.name.split("_")[1]) for p in args.scenes.glob("seed_*"))
    gt_T = {(s, o["name"]): np.asarray(o["T_cam_obj"])
            for s in seeds for o in load_frame(args.scenes / f"seed_{s:04d}")["objects"]}
    rows = load_rows(args.results, gt_T)
    models = {}
    for n in ycb.DEFAULT_OBJECTS:
        v, f = pc.load_obj_mesh(ycb.mesh_dir(args.ycb_root, n) / "textured.obj")
        models[n] = pc.sample_surface(v, f, 1500, seed=0)

    for old in OUT.glob("week3_compare_seed*.png"):  # 고르는 장면이 바뀌면 예전 그림이 남지 않게
        old.unlink()
    saved = []
    for seed in pick_interesting(rows):
        p = OUT / f"week3_compare_seed{seed:04d}.png"
        triptych(load_frame(args.scenes / f"seed_{seed:04d}"), models, rows).save(p)
        saved.append(p.name)
    frames = [triptych(load_frame(args.scenes / f"seed_{s:04d}"), models, rows) for s in seeds[: args.gif_seeds]]
    w = 1200  # GIF는 가볍게: 가로 1200 px로 줄인다
    frames = [f.resize((w, round(f.height * w / f.width)), Image.LANCZOS) for f in frames]
    frames[0].save(OUT / "week3_compare.gif", save_all=True, append_images=frames[1:], duration=1200, loop=0)
    bar_chart(rows)
    accuracy_speed_chart(rows)
    print("saved", saved + ["week3_compare.gif", "week3_rot_error_by_object.png", "week3_accuracy_vs_speed.png"])

if __name__ == "__main__":
    main()

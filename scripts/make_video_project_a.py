"""5주차: 프로젝트 A 전체 흐름 영상 (포트폴리오용). CPU로 1~2분.

  MUJOCO_GL=egl python scripts/make_video_project_a.py

장면 4개(물체 종류별 1개)마다 세 단계를 이어 붙인다:
  1. RGB-D 카메라 입력 (RGB | 깊이 + 물체 마스크)
  2. FoundationPose가 추정한 6D 자세 (CAD 점을 카메라 영상 위에 겹침)
  3. 그 자세로 Franka가 잡기 (고정 카메라 | 가까운 3D 시점)
만드는 파일:
- docs/images/project_a/project_a_demo.mp4  (전체, 1280x520, 20 fps)
- docs/images/project_a/project_a_grasps.gif (README용, 네 장면의 잡기만 2x2로)
- docs/images/project_a/project_a_overview.png (첫 장면으로 만든 전체 흐름 한 장)
3주차 결과(foundationpose_eval.jsonl의 T_est)와 4주차 결과(grasp_eval.jsonl)를 쓴다. ffmpeg가 필요하다.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from cv_physical_ai.pose_grasp import grasp as G
from cv_physical_ai.pose_grasp import pointcloud as pc
from cv_physical_ai.pose_grasp import ycb
from cv_physical_ai.pose_grasp.execute import FrankaGrasper
from cv_physical_ai.pose_grasp.render import RGBDRenderer
from cv_physical_ai.pose_grasp.scene import PoseGraspScene, SceneConfig
from cv_physical_ai.pose_grasp.transforms import transform_points

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "project_a"
W, H, BAR = 640, 480, 40
FPS = 20
FONT = font_manager.findfont("DejaVu Sans")
PINK, GREEN = (255, 60, 200), (60, 230, 90)


def font(size):
    return ImageFont.truetype(FONT, size)


def frame(left: np.ndarray, right: np.ndarray, title: str, tag: str = "", tag_color=(255, 255, 255)) -> Image.Image:
    """좌우 두 칸 + 위쪽 제목 줄 → 1280 x 520."""
    im = Image.new("RGB", (W * 2, H + BAR), (0, 0, 0))
    im.paste(Image.fromarray(left), (0, BAR))
    im.paste(Image.fromarray(right), (W, BAR))
    d = ImageDraw.Draw(im)
    d.text((12, 8), title, fill=(255, 255, 255), font=font(22))
    if tag:
        tw = d.textlength(tag, font=font(22))
        d.text((W * 2 - tw - 12, 8), tag, fill=tag_color, font=font(22))
    return im


def depth_panel(depth: np.ndarray, mask: np.ndarray, target_id: int) -> np.ndarray:
    """깊이(0.4~1.6 m)를 색으로, 목표 물체 마스크 테두리를 흰색으로."""
    cmap = matplotlib.colormaps["turbo"]
    z = np.clip((depth - 0.4) / 1.2, 0, 1)
    img = (cmap(1 - z)[..., :3] * 255).astype(np.uint8)
    m = mask == target_id
    edge = m ^ np.roll(m, 1, 0) | m ^ np.roll(m, 1, 1)
    img[edge] = 255
    return img


def overlay(rgb: np.ndarray, pts_cam: np.ndarray, K: np.ndarray, color) -> np.ndarray:
    im = Image.fromarray((rgb.astype(np.uint16) * 7 // 10).astype(np.uint8))
    d = ImageDraw.Draw(im)
    p = pts_cam[pts_cam[:, 2] > 0.05]
    uv = p[:, :2] / p[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    for u, v in uv[::2]:
        d.rectangle([u - 1, v - 1, u + 1, v + 1], fill=color)
    return np.asarray(im)


def overview(panels: list[tuple[np.ndarray, str, str]]) -> Image.Image:
    """[(이미지, 제목, 설명)] 4칸을 화살표로 이은 흐름 그림."""
    w, h, gap, top, bottom = 400, 300, 46, 56, 70
    im = Image.new("RGB", (len(panels) * w + (len(panels) - 1) * gap + 20, h + top + bottom), "white")
    d = ImageDraw.Draw(im)
    for i, (img, title, sub) in enumerate(panels):
        x = 10 + i * (w + gap)
        im.paste(Image.fromarray(img).resize((w, h), Image.LANCZOS), (x, top))
        d.text((x, 14), title, fill=(20, 20, 20), font=font(22))
        for j, line in enumerate(sub.split("\n")):
            d.text((x, top + h + 10 + j * 24), line, fill=(80, 80, 80), font=font(17))
        if i < len(panels) - 1:
            ax, ay = x + w + 8, top + h // 2
            d.line([ax, ay, ax + gap - 16, ay], fill=(60, 60, 60), width=4)
            d.polygon([(ax + gap - 16, ay - 9), (ax + gap - 4, ay), (ax + gap - 16, ay + 9)], fill=(60, 60, 60))
    return im


def pick_cases(results: Path) -> list[tuple[int, str]]:
    """물체 종류별로 FoundationPose(노이즈 0) 잡기에 성공한 장면 하나씩. ICP가 실패한 장면을 먼저 고른다."""
    rows = [json.loads(x) for x in (results / "grasp_eval.jsonl").read_text(encoding="utf-8").splitlines()]
    by = {(r["method"], r["noise_mm"], r["seed"], r["object"]): r for r in rows}
    cases = []
    for obj in ("003_cracker_box", "004_sugar_box", "005_tomato_soup_can", "010_potted_meat_can"):
        ok = [k for k, r in by.items() if k[0] == "foundationpose" and k[1] == 0.0 and k[3] == obj and r["success"]]
        ok.sort(key=lambda k: (by[("icp", 0.0, k[2], obj)]["success"], k[2]))
        cases.append((ok[0][2], obj))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pose_grasp_scene.yaml")
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "project_a")
    args = ap.parse_args()

    est = {}
    for line in (args.results / "foundationpose_eval.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["noise_mm"] == 0.0:
            est[(r["seed"], r["object"])] = r
    cases = pick_cases(args.results)
    cfg = SceneConfig.from_yaml(args.config)
    scene = PoseGraspScene(cfg)
    cam_r = RGBDRenderer(scene)
    live = mujoco.Renderer(scene.model, H, W)
    grasper = FrankaGrasper(scene)
    models = {}
    for n in ycb.DEFAULT_OBJECTS:
        v, f = pc.load_obj_mesh(ycb.mesh_dir(cfg.ycb_root, n) / "textured.obj")
        models[n] = pc.sample_surface(v, f, 2500, seed=0)

    video, grid_clips = [], []
    for i, (seed, name) in enumerate(cases):
        active = scene.reset(seed)
        obj = next(o for o in active if o.name == name)
        fr = cam_r.render()
        label = name.split("_", 1)[1].replace("_", " ")
        head = f"Scene {seed}  |  target: {label}"
        tid = 1 + [o.name for o in active].index(name)
        # 1. 입력
        f1 = frame(fr.rgb, depth_panel(fr.depth, fr.mask, tid), f"{head}  |  1. RGB-D camera input (RGB | depth + mask)")
        video += [f1] * int(1.5 * FPS)
        # 2. 자세 추정
        T_est = np.asarray(est[(seed, name)]["T_est"])
        pts = transform_points(T_est, models[name])
        f2 = frame(overlay(fr.rgb, pts, fr.K, PINK), overlay(fr.rgb, transform_points(fr.T_cam_obj[name], models[name]),
                   fr.K, GREEN), f"{head}  |  2. FoundationPose 6D pose (pink) vs ground truth (green)",
                   f"rot err {est[(seed, name)]['rot_err_deg']:.1f}°")
        video += [f2] * int(2.0 * FPS)
        # 3. 잡기
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        p = scene.data.xpos[obj.body_id]
        cam.lookat[:] = [p[0], p[1], 0.12]
        cam.distance, cam.azimuth, cam.elevation = 0.8, 210.0, -28.0
        left, right = [], []

        def rec(left=left, right=right, cam=cam):
            live.update_scene(scene.data, camera=scene.camera_id)
            left.append(live.render().copy())
            live.update_scene(scene.data, cam)
            right.append(live.render().copy())

        T_base = fr.T_world_cam @ T_est
        res = grasper.run(obj, G.object_candidates(name, scene.body_frame_vertices(obj)), T_base,
                          record=rec, every=50)
        verdict, col = ("SUCCESS", GREEN) if res.success else ("FAILED", (255, 90, 90))
        clip = [frame(a, b, f"{head}  |  3. Grasp with the estimated pose") for a, b in zip(left, right, strict=True)]
        clip += [frame(left[-1], right[-1], f"{head}  |  3. Grasp with the estimated pose", verdict, col)] * FPS
        video += clip
        grid_clips.append([Image.fromarray(b) for b in right] + [Image.fromarray(right[-1])] * 10)
        if i == 0:
            overview([
                (fr.rgb, "1. RGB-D camera", "RGB 640x480 + depth\n(Orbbec Astra S-like)"),
                (depth_panel(fr.depth, fr.mask, tid), "2. Depth + object mask", "which pixels belong\nto the target"),
                (overlay(fr.rgb, pts, fr.K, PINK), "3. 6D pose estimate", "FoundationPose vs ICP\n(CAD points on the image)"),
                (right[-1], "4. Grasp with Franka", "pose → grasp pose → IK\n→ approach, close, lift"),
            ]).save(OUT / "project_a_overview.png")
        print(f"clip {i}: seed {seed} {name} {res.outcome}", flush=True)

    # MP4 (ffmpeg에 PNG 파이프로)
    with tempfile.TemporaryDirectory() as tmp:
        for k, im in enumerate(video):
            im.save(Path(tmp) / f"{k:05d}.png", compress_level=1)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(Path(tmp) / "%05d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart",
                        str(OUT / "project_a_demo.mp4")], check=True)
    # README용 GIF: 네 장면의 3D 시점 잡기를 2x2로, 작게
    n = min(len(c) for c in grid_clips)
    gw, gh = W // 2, H // 2
    gif = []
    for k in range(0, n, 2):
        g = Image.new("RGB", (gw * 2, gh * 2))
        for j, c in enumerate(grid_clips):
            g.paste(c[k].resize((gw, gh), Image.LANCZOS), ((j % 2) * gw, (j // 2) * gh))
        gif.append(g.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
    gif[0].save(OUT / "project_a_grasps.gif", save_all=True, append_images=gif[1:], duration=100, loop=0)
    live.close()
    cam_r.close()
    print("saved project_a_demo.mp4, project_a_grasps.gif")


if __name__ == "__main__":
    main()

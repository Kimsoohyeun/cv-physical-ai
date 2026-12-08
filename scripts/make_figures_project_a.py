"""프로젝트 A 설명 그림을 다시 만든다 (docs/images/project_a/).

  MUJOCO_GL=egl python scripts/make_figures_project_a.py
- week1_scene_seed0.png: 시드 0 장면 RGB
- week2_depth_mask.png:  RGB / depth(픽셀값 = 거리 m) / 머그 마스크
- week2_icp_topdown.png: 위에서 본 머그. 관측 점(빨강)과 CAD 모델(파랑), ICP 전후
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from cv_physical_ai.pose_grasp import ycb
from cv_physical_ai.pose_grasp.render import RGBDRenderer, backproject
from cv_physical_ai.pose_grasp.scene import PoseGraspScene, SceneConfig
from cv_physical_ai.pose_grasp.transforms import make_T, transform_points

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "project_a"
OBJ = "025_mug"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = SceneConfig.from_yaml(ROOT / "configs" / "pose_grasp_scene.yaml", root=ROOT)
    scene = PoseGraspScene(cfg)
    r = RGBDRenderer(scene)
    active = scene.reset(0)
    f = r.render()
    Image.fromarray(f.rgb).save(OUT / "week1_scene_seed0.png")
    k = [o.name for o in active].index(OBJ) + 1

    # 그림 1: RGB / depth / mask
    v, u = np.nonzero(f.mask == k)
    vc, uc = int(np.median(v)), int(np.median(u))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].imshow(f.rgb)
    ax[0].set_title("1) RGB")
    im = ax[1].imshow(f.depth, cmap="turbo", vmin=0.6, vmax=1.6)
    ax[1].set_title("2) depth: pixel value = distance [m]")
    plt.colorbar(im, ax=ax[1], fraction=0.035)
    ax[1].plot(uc, vc, "w+", ms=14, mew=2)
    ax[1].annotate(f"{f.depth[vc, uc]:.3f} m", (uc, vc), (uc + 25, vc - 25), color="w", fontsize=11)
    ov = f.rgb.copy() // 3
    ov[f.mask > 0] = [90, 90, 90]
    ov[f.mask == k] = [255, 60, 60]
    ax[2].imshow(ov)
    ax[2].set_title("3) mask: red = mug pixels")
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "week2_depth_mask.png", dpi=90)
    plt.close(fig)

    # 그림 2: 위에서 본 머그, ICP 전(일부러 70도·3.6 cm 어긋난 초기값) / 후(정답 포즈)
    pts = backproject(f.depth, f.K, f.mask == k)
    model = ycb.load_obj_vertices(ycb.mesh_dir(cfg.ycb_root, OBJ) / "textured.obj")[::6]
    T_gt = f.T_cam_obj[OBJ]
    th = np.deg2rad(70)
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    T0 = T_gt @ make_T(Rz, [0.03, 0.02, 0])
    Tw = f.T_world_cam
    P = transform_points(Tw, pts)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
    panels = [(transform_points(Tw @ T0, model), "Start: model guess is off (rotated 70 deg, shifted 3.6 cm)"),
              (transform_points(Tw @ T_gt, model), "ICP result goal: red sits on the blue surface")]
    for a, (M, title) in zip(ax, panels):
        a.scatter(M[:, 0] * 100, M[:, 1] * 100, s=2, c="tab:blue", alpha=0.25, label="CAD model (whole mug)")
        a.scatter(P[:, 0] * 100, P[:, 1] * 100, s=3, c="red",
                  label="observed from depth (only the side the camera sees)")
        a.set_title(title, fontsize=10)
        a.set_aspect("equal")
        a.set_xlabel("world x [cm]")
    ax[0].set_ylabel("world y [cm]")
    ax[0].legend(loc="lower left", fontsize=8)
    plt.suptitle("Top-down view of the mug (seed 0)")
    plt.tight_layout()
    plt.savefig(OUT / "week2_icp_topdown.png", dpi=90)
    plt.close(fig)
    r.close()
    print("saved", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()

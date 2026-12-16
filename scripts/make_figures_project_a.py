"""프로젝트 A 설명 그림을 다시 만든다 (docs/images/project_a/).

  MUJOCO_GL=egl python scripts/make_figures_project_a.py
- week1_scene_seed0.png: 시드 0 장면 RGB
- week2_depth_mask.png:  RGB / depth(픽셀값 = 거리 m) / 머그 마스크
- week2_icp_topdown.png: 위에서 본 머그. 관측 점(빨강)과 CAD 모델(파랑), ICP 전후
- week3_foundationpose_idea.png: FoundationPose 3단계(가설 → 다듬기 → 점수) 설명 그림.
  우리 렌더러로 머그를 여러 자세로 그린 "설명용"이며 실제 FoundationPose 출력이 아니다.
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
    fig_foundationpose_idea(scene, r, active, f, k)
    r.close()
    print("saved", sorted(p.name for p in OUT.glob("*.png")))


def fig_foundationpose_idea(scene, r, active, f, k):
    import mujoco
    from scipy.spatial.transform import Rotation

    mug = active[k - 1]
    v, u = np.nonzero(f.mask == k)
    pad = 30
    v0, v1, u0, u1 = max(v.min() - pad, 0), v.max() + pad, max(u.min() - pad, 0), u.max() + pad
    a = scene._free_qpos_adr(mug)
    q0 = scene.data.qpos.copy()
    d, m = scene.data, scene.model

    def render_mug(rot=None):
        """머그만 남기고, 머그를 질량 중심 기준으로 rot만큼 더 돌려서 그린다."""
        d.qpos[:] = q0
        for i, o in enumerate(o for o in active if o is not mug):
            b = scene._free_qpos_adr(o)
            d.qpos[b:b + 3] = [20 + i, 20, -5]
        mujoco.mj_forward(m, d)
        if rot is not None:
            c, p = d.xipos[mug.body_id].copy(), d.qpos[a:a + 3].copy()
            g = Rotation.from_quat(d.qpos[a + 3:a + 7][[1, 2, 3, 0]])
            d.qpos[a + 3:a + 7] = (rot * g).as_quat()[[3, 0, 1, 2]]
            d.qpos[a:a + 3] = c + rot.apply(p - c)
            mujoco.mj_forward(m, d)
        return r.render().rgb[v0:v1, u0:u1]

    rng = np.random.default_rng(3)
    hyps = [Rotation.random(random_state=int(rng.integers(1_000_000))) for _ in range(6)]
    near = Rotation.from_rotvec(rng.normal(size=3) * 0.12)
    fig = plt.figure(figsize=(15, 6.2))
    gs = fig.add_gridspec(2, 7)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(f.rgb[v0:v1, u0:u1])
    ax.set_title("input: real RGB-D\n(+ mask, CAD, K)")
    ax.axis("off")
    for i, h in enumerate(hyps):
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(render_mug(h))
        ax.set_title(f"1) hypothesis {i + 1}\n(rendered CAD)", fontsize=9)
        ax.axis("off")
    steps = [(near, "2) refine: compare\nwith input, nudge"),
             (Rotation.from_rotvec(near.as_rotvec() * 0.3), "2) refine: closer"),
             (None, "2) refine: matches")]
    for i, (rot, title) in enumerate(steps):
        ax = fig.add_subplot(gs[1, i + 1])
        ax.imshow(render_mug(rot))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, 4:])
    ax.axis("off")
    ax.text(0, 0.75, "3) score: rank all refined hypotheses,\n    keep the best one -> T_cam_obj", fontsize=12)
    ax.text(0, 0.35, "ICP: depth shape only, starts from\n'standing upright' guesses\n"
            "FoundationPose: RGB + depth, hundreds of\nguesses in every direction, learned refine",
            fontsize=10, color="dimgray")
    plt.suptitle("How FoundationPose works (illustration made with our MuJoCo renderer, "
                 "not real FoundationPose output)", fontsize=11)
    plt.tight_layout()
    plt.savefig(OUT / "week3_foundationpose_idea.png", dpi=90)
    plt.close(fig)
    d.qpos[:] = q0
    mujoco.mj_forward(m, d)


if __name__ == "__main__":
    main()

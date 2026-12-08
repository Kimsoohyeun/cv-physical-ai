"""시드마다 장면을 배치하고 RGB-D + 정답을 저장한다.

사용 (저장소 루트에서):
  MUJOCO_GL=egl python scripts/generate_pose_dataset.py --seeds 0 100 --out data/pose_scenes
"""
import argparse
import time
from pathlib import Path

from cv_physical_ai.pose_grasp.dataset import save_frame
from cv_physical_ai.pose_grasp.render import RGBDRenderer
from cv_physical_ai.pose_grasp.scene import PoseGraspScene, SceneConfig

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "pose_grasp_scene.yaml")
    ap.add_argument("--seeds", type=int, nargs=2, default=[0, 100], metavar=("START", "STOP"))
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "pose_scenes")
    args = ap.parse_args()

    cfg = SceneConfig.from_yaml(args.config, root=ROOT)
    scene = PoseGraspScene(cfg)
    renderer = RGBDRenderer(scene)
    t0 = time.time()
    for seed in range(*args.seeds):
        active = scene.reset(seed)
        frame = renderer.render()
        d = save_frame(args.out, seed, frame, [o.name for o in active])
        print(d.name, {k: v for k, v in frame.visible_px.items()})
    renderer.close()
    print(f"{args.seeds[1] - args.seeds[0]}개, {time.time() - t0:.1f} s")

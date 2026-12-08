"""pose_grasp 테스트 공용 픽스처.

MuJoCo Menagerie(Franka)와 YCB 메시가 있어야 돈다. 없으면 건너뛴다.
경로는 환경 변수로 바꿀 수 있다: MENAGERIE_PANDA_DIR, YCB_ROOT
"""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MUJOCO_GL", "egl")


@pytest.fixture(scope="session")
def scene_cfg():
    from cv_physical_ai.pose_grasp.scene import SceneConfig

    cfg = SceneConfig.from_yaml(ROOT / "configs" / "pose_grasp_scene.yaml", root=ROOT)
    if os.environ.get("MENAGERIE_PANDA_DIR"):
        cfg.menagerie_panda_dir = Path(os.environ["MENAGERIE_PANDA_DIR"])
    if os.environ.get("YCB_ROOT"):
        cfg.ycb_root = Path(os.environ["YCB_ROOT"])
    if not (cfg.menagerie_panda_dir / "scene.xml").exists():
        pytest.skip(f"Menagerie 없음: {cfg.menagerie_panda_dir}")
    if not all((cfg.ycb_root / n / "google_16k" / "textured.obj").exists() for n in cfg.objects):
        pytest.skip(f"YCB 메시 없음: {cfg.ycb_root} (scripts/download_ycb.py)")
    return cfg


@pytest.fixture(scope="session")
def scene(scene_cfg):
    from cv_physical_ai.pose_grasp.scene import PoseGraspScene

    return PoseGraspScene(scene_cfg)


@pytest.fixture(scope="session")
def renderer(scene):
    from cv_physical_ai.pose_grasp.render import RGBDRenderer

    r = RGBDRenderer(scene)
    yield r
    r.close()

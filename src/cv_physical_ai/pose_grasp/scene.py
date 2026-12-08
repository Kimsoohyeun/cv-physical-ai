"""MuJoCo 장면: 책상 + Franka Panda(MuJoCo Menagerie) + YCB 물체, 시드로 배치.

물체 바디 좌표계 = YCB OBJ 파일 좌표계가 되도록 메시 지오메트리를 바디 원점에 둔다.
(MuJoCo는 메시를 질량 중심으로 옮기지만, geom pos/quat을 비워 두면 원래 좌표로 되돌려 놓는다.
 tests/test_scene.py 가 이것을 확인한다.)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

from . import ycb
from .transforms import look_at_xyaxes

CAMERA_NAME = "rgbd"
TABLE_TOP_Z = 0.0  # 로봇 바닥과 책상 윗면이 z=0


@dataclass
class SceneConfig:
    menagerie_panda_dir: Path
    ycb_root: Path
    objects: list[str]
    objects_per_scene: int = 3
    place_x: tuple[float, float] = (0.40, 0.68)
    place_y: tuple[float, float] = (-0.22, 0.22)
    min_center_dist: float = 0.13
    drop_height: float = 0.02
    settle_time: float = 1.5
    camera: dict = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path, root: Path | None = None) -> SceneConfig:
        path = Path(path)
        root = (Path(root) if root else path.parent.parent).resolve()
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key in ("menagerie_panda_dir", "ycb_root"):
            p = Path(raw[key])
            raw[key] = p if p.is_absolute() else root / p
        return cls(**raw)


def build_spec(cfg: SceneConfig) -> mujoco.MjSpec:
    """로봇 + 책상 + 물체 후보 전체(free joint)를 담은 MjSpec을 만든다.

    물체는 모두 모델에 넣고, 이번 장면에 안 쓰는 물체는 멀리(z=-5) 치워 둔다.
    그래야 시드가 바뀌어도 모델 구조(qpos 크기)가 같다.
    """
    spec = mujoco.MjSpec.from_file(str(cfg.menagerie_panda_dir / "scene.xml"))
    cam = cfg.camera
    spec.visual.global_.offwidth = max(cam["width"], 640)
    spec.visual.global_.offheight = max(cam["height"], 480)

    wb = spec.worldbody
    # 원래 바닥은 책상 아래로 내린다
    floor = spec.geom("floor")
    floor.pos = [0, 0, -0.75]
    table = wb.add_body(name="table", pos=[0.45, 0, TABLE_TOP_Z - 0.025])
    table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.45, 0.5, 0.025],
                   rgba=[0.55, 0.45, 0.35, 1])

    wb.add_camera(name=CAMERA_NAME, pos=cam["pos"], fovy=cam["fovy_deg"],
                  xyaxes=look_at_xyaxes(np.array(cam["pos"]), np.array(cam["target"])).tolist())

    for name in cfg.objects:
        d = ycb.mesh_dir(cfg.ycb_root, name)
        spec.add_texture(name=f"{name}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                         file=str(d / "texture_map.png"))
        mat = spec.add_material(name=f"{name}_mat")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_tex"
        spec.add_mesh(name=f"{name}_mesh", file=str(d / "textured.obj"))
        body = wb.add_body(name=name, pos=[0, 0, -5])
        body.add_freejoint(name=f"{name}_free")
        # 충돌은 메시의 볼록 껍질(MuJoCo 기본). 밀도 500 kg/m^3 정도로 가볍게.
        body.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_mesh",
                      material=f"{name}_mat", density=500, friction=[1.0, 0.01, 0.001])
    return spec


@dataclass
class PlacedObject:
    name: str
    body_id: int
    geom_id: int


class PoseGraspScene:
    """장면 모델 하나를 만들어 두고, reset(seed)로 물체 배치만 바꾼다."""

    def __init__(self, cfg: SceneConfig):
        self.cfg = cfg
        self.spec = build_spec(cfg)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        self.camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA_NAME)
        self.all_objects = [
            PlacedObject(n,
                         mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n),
                         mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{n}_geom"))
            for n in cfg.objects
        ]
        self.active: list[PlacedObject] = []

    def _free_qpos_adr(self, obj: PlacedObject) -> int:
        jnt = self.model.body_jntadr[obj.body_id]
        return int(self.model.jnt_qposadr[jnt])

    def _sample_xy(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """서로 min_center_dist 이상 떨어진 xy n개 (거절 샘플링)."""
        c = self.cfg
        for _ in range(1000):
            xy = np.column_stack([rng.uniform(*c.place_x, n), rng.uniform(*c.place_y, n)])
            d = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + np.eye(n) * 9
            if d.min() >= c.min_center_dist:
                return xy
        raise RuntimeError("물체 배치 실패: place 영역이 좁거나 min_center_dist가 크다")

    def reset(self, seed: int) -> list[PlacedObject]:
        """시드로 물체 고르기·위치·yaw를 정하고, 떨어뜨려 자리 잡게 한 뒤 활성 물체 목록을 돌려준다."""
        m, d, c = self.model, self.data, self.cfg
        rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home"))

        idx = rng.choice(len(self.all_objects), size=c.objects_per_scene, replace=False)
        self.active = [self.all_objects[i] for i in sorted(idx)]
        xy = self._sample_xy(rng, len(self.active))

        for k, obj in enumerate(self.all_objects):  # 안 쓰는 물체는 서로 겹치지 않게 멀리
            a = self._free_qpos_adr(obj)
            d.qpos[a:a + 7] = [10 + k, 10, -5, 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        for obj, (x, y) in zip(self.active, xy):
            a = self._free_qpos_adr(obj)
            yaw = rng.uniform(-np.pi, np.pi)
            # 메시의 가장 낮은 점이 책상 위 drop_height에 오도록 z를 정한다
            zmin = self._mesh_min_z(obj)
            d.qpos[a:a + 3] = [x, y, TABLE_TOP_Z - zmin + c.drop_height]
            d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        d.qvel[:] = 0
        for _ in range(int(c.settle_time / m.opt.timestep)):
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        return self.active

    def _mesh_min_z(self, obj: PlacedObject) -> float:
        """바디 좌표계(=OBJ 좌표계)에서 메시 꼭짓점의 최소 z."""
        return float(self.body_frame_vertices(obj)[:, 2].min())

    def body_frame_vertices(self, obj: PlacedObject) -> np.ndarray:
        """MuJoCo에 들어간 메시 꼭짓점을 바디 좌표계로 옮겨 돌려준다 (N, 3) [m]."""
        from .transforms import make_T, quat_wxyz_to_R, transform_points

        m = self.model
        mesh_id = m.geom_dataid[obj.geom_id]
        a, n = m.mesh_vertadr[mesh_id], m.mesh_vertnum[mesh_id]
        v = m.mesh_vert[a:a + n].astype(np.float64)
        T_body_geom = make_T(quat_wxyz_to_R(m.geom_quat[obj.geom_id]), m.geom_pos[obj.geom_id])
        return transform_points(T_body_geom, v)

"""장면 한 개(시드 하나)를 디스크에 저장/불러오기.

폴더 구조 (BOP 형식과 비슷하게):
  <out>/seed_0000/rgb.png     uint8 RGB
  <out>/seed_0000/depth.png   uint16, 값 × depth_scale_mm = mm  (기본 0.1 mm 단위, 최대 6.5 m)
  <out>/seed_0000/mask.png    uint8, 0 = 배경, k = objects[k-1]
  <out>/seed_0000/meta.json   K, T_world_cam, 물체별 T_cam_obj·보이는 픽셀 수, 시드
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:  # 실제 import는 하지 않는다: FoundationPose 컨테이너(MuJoCo 없음)에서도 load_frame을 쓰기 위해
    from .render import Frame

DEPTH_SCALE_MM = 0.1


def save_frame(out_dir: Path, seed: int, frame: Frame, object_names: list[str]) -> Path:
    d = Path(out_dir) / f"seed_{seed:04d}"
    d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame.rgb).save(d / "rgb.png")
    depth_u16 = np.clip(np.round(frame.depth * 1000.0 / DEPTH_SCALE_MM), 0, 65535).astype(np.uint16)
    Image.fromarray(depth_u16).save(d / "depth.png")
    Image.fromarray(frame.mask).save(d / "mask.png")
    meta = {
        "seed": seed,
        "depth_scale_mm": DEPTH_SCALE_MM,
        "K": frame.K.tolist(),
        "T_world_cam": frame.T_world_cam.tolist(),
        "objects": [
            {"mask_id": k, "name": n, "T_cam_obj": frame.T_cam_obj[n].tolist(),
             "visible_px": frame.visible_px[n]}
            for k, n in enumerate(object_names, start=1)
        ],
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return d


def load_frame(d: Path) -> dict:
    """save_frame의 반대. depth는 float32 [m]로 되돌린다."""
    d = Path(d)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    depth = np.asarray(Image.open(d / "depth.png"), dtype=np.float32) * meta["depth_scale_mm"] / 1000.0
    return {
        "rgb": np.asarray(Image.open(d / "rgb.png")),
        "depth": depth,
        "mask": np.asarray(Image.open(d / "mask.png")),
        "K": np.array(meta["K"]),
        "T_world_cam": np.array(meta["T_world_cam"]),
        "objects": [{**o, "T_cam_obj": np.array(o["T_cam_obj"])} for o in meta["objects"]],
        "seed": meta["seed"],
    }

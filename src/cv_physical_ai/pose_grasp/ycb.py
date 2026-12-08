"""YCB 물체(Google 16k 스캔 메시) 내려받기와 경로.

YCB 메시는 Git에 넣지 않는다 (data/ 는 .gitignore). `python scripts/download_ycb.py`로 받는다.
출처: https://www.ycbbenchmarks.com (CC BY 4.0)
"""
from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{name}_google_16k.tgz"

# 1주차 물체 6종: 상자 2, 원통 3, 비대칭(손잡이) 1. 그리퍼(최대 8 cm 벌림)로 잡을 수 있는 크기 위주.
DEFAULT_OBJECTS = (
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "010_potted_meat_can",
    "025_mug",
)


def mesh_dir(root: Path, name: str) -> Path:
    return Path(root) / name / "google_16k"


def download(root: Path, names=DEFAULT_OBJECTS) -> list[Path]:
    """없는 물체만 내려받아 root/<name>/google_16k/ 에 푼다."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for name in names:
        d = mesh_dir(root, name)
        if not (d / "textured.obj").exists():
            tgz = root / f"{name}_google_16k.tgz"
            urllib.request.urlretrieve(URL.format(name=name), tgz)
            with tarfile.open(tgz) as tf:
                tf.extractall(root, filter="data")
            tgz.unlink()
        out.append(d)
    return out


def load_obj_vertices(path: Path) -> np.ndarray:
    """OBJ 파일의 꼭짓점 (N, 3) [m]만 읽는다 (CAD 모델 점구름, ICP·ADD-S에 쓴다)."""
    verts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(v) for v in line.split()[1:4]])
    return np.asarray(verts, dtype=np.float64)

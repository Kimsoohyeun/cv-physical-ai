"""YCB 물체 메시를 data/ycb 에 내려받는다 (약 60 MB).  사용: python scripts/download_ycb.py"""
from pathlib import Path

from cv_physical_ai.pose_grasp import ycb

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    for p in ycb.download(ROOT / "data" / "ycb"):
        print("ok", p)

"""평가 공용 모듈: 채점 묶음, 표 만들기, 노이즈 재현성, MuJoCo 없이 import 되는지."""
import subprocess
import sys

import numpy as np

from cv_physical_ai.pose_grasp.evaluation import add_depth_noise, compare, score, summarize
from cv_physical_ai.pose_grasp.transforms import make_T


def _row(method, seed, obj, rot, adds, ok):
    return {"method": method, "seed": seed, "noise_mm": 0.0, "object": obj, "rot_err_deg": rot,
            "center_err_mm": 1.0, "adds_mm": adds, "adds_pass": ok, "time_s": 0.5}


def test_score_identity():
    pts = np.random.default_rng(0).random((100, 3))
    s = score(pts, 0.1, np.eye(4), np.eye(4))
    assert s["adds_pass"] and s["rot_err_deg"] < 1e-6 and s["adds_mm"] == 0


def test_score_shifted_10mm_fails_small_object():
    pts = np.random.default_rng(0).random((100, 3)) * 0.05
    s = score(pts, 0.05, np.eye(4), make_T(np.eye(3), [0.01, 0, 0]))  # 지름 50 mm의 10% = 5 mm < 10 mm
    assert not s["adds_pass"] and abs(s["center_err_mm"] - 10) < 1e-6


def test_noise_same_seed_same_noise():
    d = np.ones((4, 5), np.float32)
    np.testing.assert_array_equal(add_depth_noise(d, 2, seed=3), add_depth_noise(d, 2, seed=3))
    assert add_depth_noise(d, 0, seed=3) is d


def test_summarize_and_compare_tables():
    a = [_row("icp", 0, "mug", 1, 1, True), _row("icp", 1, "mug", 30, 2, True)]
    b = [_row("fp", 0, "mug", 2, 1, True)]  # 시드 1이 없다 → 비교는 시드 0만
    assert "| 전체 | 0 | 2 | 100% |" in summarize(a, "t")
    c = compare({"ICP": a, "FP": b})
    assert "| ICP | 0 | 1 |" in c and "| FP | 0 | 1 |" in c


def test_dataset_and_evaluation_import_without_mujoco():
    """FoundationPose 컨테이너에는 MuJoCo가 없다. 이 두 모듈은 MuJoCo 없이 import 되어야 한다."""
    code = ("import sys; import cv_physical_ai.pose_grasp.dataset, cv_physical_ai.pose_grasp.evaluation; "
            "assert 'mujoco' not in sys.modules, 'mujoco imported'")
    subprocess.run([sys.executable, "-c", code], check=True)

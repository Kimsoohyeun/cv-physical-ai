"""잡기 자세(파지 포즈) 정하기. MuJoCo에 의존하지 않는 순수 numpy 모듈.

용어
- 잡기 좌표계(grasp frame): 원점 = 두 손가락 패드 사이 가운데(TCP),
  z = 손이 다가가는 방향(물체 쪽), y = 손가락이 닫히는 축, x = y × z.
- T_obj_grasp: 물체 좌표계(YCB OBJ 좌표계)에서 본 잡기 좌표계. 물체마다 CAD에서 미리 계산한다.
- T_base_grasp = T_base_cam · T_cam_obj · T_obj_grasp: 로봇 바닥(=월드) 기준 잡기 자세.

후보 만들기 (평행 그리퍼, Franka 최대 벌림 80 mm)
- 물체 좌표축 ±x, ±y, ±z 6방향에서 다가가는 경우를 본다.
- 다가가는 쪽 끝면에서 GRASP_DEPTH만큼 들어간 "얇은 단면"의 꼭짓점들로 손가락이 닫히는 방향의 폭과 가운데를 잰다.
  남은 두 축 중 폭이 MAX_WIDTH 이하인 축마다 후보 하나.
- 단면 폭이 물체 전체 폭의 70% 미만이면(머스터드 뚜껑처럼 가늘어지는 곳) 뺀다.
- 머그는 실험에서 뺀다 (아래 UNGRASPABLE 참고).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_WIDTH = 0.075  # [m] Franka 최대 벌림 0.08 m에서 여유 5 mm
GRASP_DEPTH = 0.03  # [m] 끝면에서 이만큼 들어간 곳을 잡는다
SLAB = 0.01  # [m] 폭을 잴 단면 두께
TAPER_RATIO = 0.7
TCP_OFFSET = 0.1034  # [m] Franka hand 원점 → 손가락 패드 가운데 (menagerie panda.xml: 0.0584 + 0.045)


@dataclass(frozen=True)
class GraspCandidate:
    T_obj_grasp: np.ndarray  # (4, 4) 물체 좌표계 기준 잡기 자세, 길이 m
    width: float  # [m] 손가락 사이 물체 폭
    label: str  # 예: "-z/y" = 물체 -z쪽(위)에서... 가 아니라 "+z 끝면에서 들어가며 y축으로 닫힘"


def _frame(approach: np.ndarray, closing: np.ndarray, origin: np.ndarray) -> np.ndarray:
    z = approach / np.linalg.norm(approach)
    y = closing - z * (closing @ z)
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = origin
    return T


def box_candidates(verts_obj: np.ndarray, depth: float = GRASP_DEPTH) -> list[GraspCandidate]:
    """물체 좌표축 6방향 접근 후보. verts_obj: (N, 3) 물체 좌표계 꼭짓점 [m]."""
    out = []
    for ax in range(3):
        for sign in (+1, -1):
            # 손은 +sign 쪽 끝면 바깥에서 -sign 방향으로 다가간다
            s = verts_obj[:, ax] * sign
            top = s.max()
            d = min(depth, (top - s.min()) / 2)
            slab = verts_obj[np.abs(s - (top - d)) < SLAB / 2]
            if len(slab) < 10:
                continue
            approach = np.zeros(3)
            approach[ax] = -sign
            for cax in (a for a in range(3) if a != ax):
                lo, hi = slab[:, cax].min(), slab[:, cax].max()
                width = hi - lo
                full = np.ptp(verts_obj[:, cax])
                # 폭이 전체 폭의 70%보다 좁으면 뚜껑·목처럼 가늘어지는 부분 → 들어 올릴 때 미끄러져 빠진다
                if width > MAX_WIDTH or width < TAPER_RATIO * full:
                    continue
                origin = (slab.min(0) + slab.max(0)) / 2
                origin[ax] = sign * (top - d)
                closing = np.zeros(3)
                closing[cax] = 1.0
                label = f"{'+' if sign > 0 else '-'}{'xyz'[ax]}/{'xyz'[cax]}"
                out.append(GraspCandidate(_frame(approach, closing, origin), float(width), label))
    return out


# 머그는 잡기 실험에서 뺀다: MuJoCo는 메시 충돌을 볼록 껍질로 계산하므로 머그가 "속이 꽉 찬 원통 + 손잡이 덩어리"
# (폭 93 mm 이상)가 되어, 최대 80 mm 벌어지는 Franka 손가락으로는 테두리도 몸통도 잡을 수 없다.
# 볼록 분해(CoACD 등)로 충돌 모양을 만들면 테두리 잡기가 가능해진다 (이후 과제).
# 머스터드 병도 뺀다: 위에서 잡을 수 있는 곳은 뚜껑·어깨뿐인데(손가락 길이 약 5 cm) 기울어진 면이라 정답 자세로도
# 들어 올리면 빠진다. 옆에서 잡기는 팔이 다른 물체를 책상에 짓누르며 시뮬레이션이 불안정해져 공정한 비교가 안 된다.
UNGRASPABLE = {
    "025_mug": "convex-hull collision makes the mug a solid block wider than the gripper",
    "006_mustard_bottle": "top-down grasp only reaches the sloped cap/shoulder; it slips even with the true pose",
}


def object_candidates(name: str, verts_obj: np.ndarray) -> list[GraspCandidate]:
    if name in UNGRASPABLE:
        return []
    return box_candidates(verts_obj)


def flip_about_approach(T: np.ndarray) -> np.ndarray:
    """평행 그리퍼는 접근축 둘레로 180도 돌려도 같은 잡기다 (손가락 두 개가 대칭)."""
    F = np.diag([-1.0, -1.0, 1.0, 1.0])
    return T @ F


def choose_grasps(cands: list[GraspCandidate], T_base_obj: np.ndarray, max_tilt_deg: float = 40.0,
                  hand_yaw_ref: np.ndarray | None = None) -> list[tuple[np.ndarray, GraspCandidate]]:
    """추정 자세로 후보를 로봇 기준으로 옮기고, 좋은 순서로 정렬한다.

    돌려주는 것: [(T_base_grasp, 후보)].
    - 기울기 = 접근축과 아래 방향(-z) 사이 각도. 위에서 내려가는 잡기만 쓴다(기울기 ≤ max_tilt_deg).
      옆에서 잡기는 팔이 이웃 물체와 책상을 쓸고 지나가 시뮬레이션이 불안정해서 뺐다.
    - 기울기가 비슷하면(15도 단위로 묶음) 로봇에서 바깥쪽으로 밀며 다가가는 방향을 먼저: 팔이 덜 꺾인다.
    - 두 손가락 대칭(180도)은 hand_yaw_ref(로봇 기준 손 x축 기준 방향)에 가까운 쪽을 고른다 → 7번 관절 한계를 피함.
    """
    down = np.array([0, 0, -1.0])
    ref = np.array([1.0, 0, 0]) if hand_yaw_ref is None else hand_yaw_ref
    out_dir = T_base_obj[:3, 3] * [1, 1, 0]
    out_dir /= np.linalg.norm(out_dir) + 1e-9
    scored = []
    for c in cands:
        T = T_base_obj @ c.T_obj_grasp
        tilt = np.degrees(np.arccos(np.clip(T[:3, 2] @ down, -1, 1)))
        if tilt > max_tilt_deg:
            continue
        Tf = flip_about_approach(T)
        first, second = (T, Tf) if T[:3, 0] @ ref >= Tf[:3, 0] @ ref else (Tf, T)
        key = (round(tilt / 15), -(T[:3, 2] @ out_dir))
        scored += [(key, 0, first, c), (key, 1, second, c)]  # 뒤집은 손 방향은 IK가 막힐 때의 예비
    scored.sort(key=lambda t: (t[0], t[1]))
    return [(T, c) for *_, T, c in scored]


def hand_from_grasp(T_base_grasp: np.ndarray, back_off: float = 0.0) -> np.ndarray:
    """잡기 좌표계(TCP) → Franka hand 바디 좌표계. back_off > 0 이면 접근축 반대로 그만큼 물러난 자세."""
    T = T_base_grasp.copy()
    T[:3, 3] = T[:3, 3] - T[:3, 2] * (TCP_OFFSET + back_off)
    return T

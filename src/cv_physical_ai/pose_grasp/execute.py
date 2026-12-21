"""MuJoCo에서 Franka로 잡기 실행: 역기구학(IK) → 접근 → 닫기 → 들기 → 판정.

로봇 바닥 좌표계 = MuJoCo 월드 좌표계 (scene.py: 로봇 바닥과 책상 윗면이 z=0).
팔은 menagerie의 위치 제어 액추에이터(ctrl = 관절 목표 각도 [rad])로 움직인다.
그리퍼 actuator8: ctrl 255 = 활짝(손가락당 0.04 m), 0 = 닫기.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import grasp as G
from .scene import PlacedObject, PoseGraspScene

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
OPEN, CLOSED = 255.0, 0.0
PRE_GRASP = 0.10  # [m] 잡기 자세에서 접근축 반대로 물러난 거리
LIFT = 0.15  # [m]
SUCCESS_RISE = 0.10  # [m] 들어 올린 뒤 물체가 이만큼 이상 올라가 있으면 성공
# YCB 실제 질량 [kg] (YCB 논문 표). 장면 배치(scene.py)는 밀도 500으로 자리 잡게 했으므로
# 배치 결과를 바꾸지 않도록, 잡는 동안에만 질량을 실제 값으로 바꿨다가 되돌린다.
YCB_MASS_KG = {"003_cracker_box": 0.411, "004_sugar_box": 0.514, "005_tomato_soup_can": 0.349,
               "006_mustard_bottle": 0.603, "010_potted_meat_can": 0.370, "025_mug": 0.118}
# menagerie 그리퍼는 위치 제어 kp=100 N/m라, 닫힌 채 물체 폭 7 cm에서 쥐는 힘이 약 3 N뿐이다.
# 실물 Franka Hand의 연속 파지력(약 70 N)에 가깝게 kp를 키운다 (힘 한계 100 N은 그대로).
GRIPPER_KP = 2000.0
GRASP_TIMESTEP = 0.001  # [s] 장면 배치는 기본 0.002 s


@dataclass
class GraspResult:
    success: bool
    outcome: str  # success | no_candidate | ik_fail | blocked | empty | dropped | sim_error
    candidate: str = ""
    rise_m: float = 0.0
    finger_gap_m: float = 0.0
    tilt_deg: float = float("nan")
    frames: list = field(default_factory=list)  # 영상용 (선택)


class FrankaGrasper:
    def __init__(self, scene: PoseGraspScene):
        self.scene = scene
        m = scene.model
        self.m = m
        self.kin = mujoco.MjData(m)  # IK 전용 (물리 상태를 건드리지 않음)
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM_JOINTS]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.qlim = m.jnt_range[jid]
        self.hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.fingers = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"finger_joint{i}") for i in (1, 2)]
        self.grip_act = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "actuator8")
        root = m.body_rootid[self.hand]
        self.robot_geom = m.body_rootid[m.geom_bodyid] == root
        self.finger_qadr = [m.jnt_qposadr[j] for j in self.fingers]

    def path_collides(self, qs: list[np.ndarray], target: PlacedObject, steps: int = 8) -> bool:
        """관절 경로(qs를 잇는 직선들)에서 로봇이 책상·다른 물체와 겹치는지 미리 검사한다.

        실제 로봇에서도 깊이 영상으로 장애물을 보고 경로를 거르는 단계에 해당한다.
        목표 물체와의 접촉은 검사하지 않는다(추정 자세가 틀리면 부딪히는 것 자체가 실험 결과다).
        """
        m, k = self.m, self.kin
        k.qpos[:] = self.scene.data.qpos
        k.qpos[self.finger_qadr] = 0.04
        for a, b in itertools.pairwise(qs):
            for t in np.linspace(0, 1, steps):
                k.qpos[self.qadr] = a + (b - a) * t
                mujoco.mj_forward(m, k)
                for i in range(k.ncon):
                    c = k.contact[i]
                    if c.dist > -0.002:
                        continue
                    r1, r2 = self.robot_geom[c.geom1], self.robot_geom[c.geom2]
                    if r1 == r2:
                        continue
                    other = c.geom2 if r1 else c.geom1
                    if other != target.geom_id:
                        return True
        return False

    def _grasp_physics(self, on: bool):
        """잡는 동안만 실제 질량·강한 그리퍼를 쓰고, 끝나면 원래 모델 값으로 되돌린다."""
        m = self.m
        if on:
            self._saved = (m.body_mass.copy(), m.body_inertia.copy(),
                           m.actuator_gainprm[self.grip_act].copy(), m.actuator_biasprm[self.grip_act].copy(),
                           m.body_gravcomp.copy(), m.geom_contype.copy(), m.geom_conaffinity.copy(), float(m.opt.timestep))
            # 이번 장면에 안 쓰는 물체는 바닥 평면(z=-0.75) 아래 z=-5에 치워져 있어, 바닥(반무한 평면)에 밀려
            # 큰 속도로 튀어 오른다. 장면 배치(1.5초)에는 영향이 없지만 잡는 몇 초 동안 시뮬레이션을 터뜨리므로,
            # 잡는 동안에는 멀리 공중에 멈춰 두고 충돌·중력을 끈다. (활성 물체와는 상호작용이 없어 결과에 영향 없음)
            d = self.scene.data
            for k, o in enumerate(self.scene.all_objects):
                if o not in self.scene.active:
                    m.body_gravcomp[o.body_id] = 1.0
                    m.geom_contype[o.geom_id] = m.geom_conaffinity[o.geom_id] = 0
                    jnt = m.body_jntadr[o.body_id]
                    a, dof = m.jnt_qposadr[jnt], m.jnt_dofadr[jnt]
                    d.qpos[a:a + 7] = [10 + k, 10, 1.0, 1, 0, 0, 0]
                    d.qvel[dof:dof + 6] = 0
            # 손이 이웃 물체를 건드릴 때 접촉이 튀지 않도록 잡는 동안에는 시간 간격을 절반으로 줄인다.
            m.opt.timestep = GRASP_TIMESTEP
            mujoco.mj_forward(m, d)
            for o in self.scene.all_objects:
                k = YCB_MASS_KG[o.name] / m.body_mass[o.body_id]
                m.body_mass[o.body_id] *= k
                m.body_inertia[o.body_id] *= k
            g0, b0 = self._saved[2], self._saved[3]
            scale = GRIPPER_KP / -b0[1]
            m.actuator_gainprm[self.grip_act, 0] = g0[0] * scale
            m.actuator_biasprm[self.grip_act, 1] = b0[1] * scale
            m.actuator_biasprm[self.grip_act, 2] = b0[2] * scale  # 감쇠도 같은 비율 (implicitfast가 감쇠를 안정적으로 처리)
        else:
            m.body_mass[:], m.body_inertia[:] = self._saved[0], self._saved[1]
            m.actuator_gainprm[self.grip_act], m.actuator_biasprm[self.grip_act] = self._saved[2], self._saved[3]
            m.body_gravcomp[:] = self._saved[4]
            m.opt.timestep = self._saved[7]
            m.geom_contype[:], m.geom_conaffinity[:] = self._saved[5], self._saved[6]

    # ---------- 역기구학 ----------
    def hand_pose(self, d: mujoco.MjData) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = d.xmat[self.hand].reshape(3, 3)
        T[:3, 3] = d.xpos[self.hand]
        return T

    def ik(self, T_target: np.ndarray, q0: np.ndarray, iters: int = 200,
           pos_tol: float = 2e-3, rot_tol_deg: float = 2.0) -> np.ndarray | None:
        """감쇠 최소제곱 IK (hand 바디 위치 + 방향). 수렴하지 못하거나 관절 한계를 넘으면 None."""
        d = self.kin
        q = q0.copy()
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, d)
            mujoco.mj_comPos(self.m, d)
            T = self.hand_pose(d)
            e_p = T_target[:3, 3] - T[:3, 3]
            R_err = T_target[:3, :3] @ T[:3, :3].T
            e_r = 0.5 * np.array([R_err[2, 1] - R_err[1, 2], R_err[0, 2] - R_err[2, 0], R_err[1, 0] - R_err[0, 1]])
            ang = np.degrees(np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1)))
            if np.linalg.norm(e_p) < pos_tol and ang < rot_tol_deg:
                return q if np.all((q >= self.qlim[:, 0]) & (q <= self.qlim[:, 1])) else None
            mujoco.mj_jacBody(self.m, d, jacp, jacr, self.hand)
            J = np.vstack([jacp[:, self.dadr], jacr[:, self.dadr]])
            e = np.concatenate([e_p, e_r])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.qlim[:, 0], self.qlim[:, 1])
        return None

    def recover(self):
        """시뮬레이션이 터진 뒤에는 MjData를 새로 만든다 (남은 값이 다음 장면 배치를 망치지 않게)."""
        self.scene.data = mujoco.MjData(self.m)

    # ---------- 실행 ----------
    def _move(self, q_from, q_to, grip, seconds, record=None, every=0):
        d = self.scene.data
        n = max(1, round(seconds / self.m.opt.timestep))
        for i in range(n):
            s = (i + 1) / n
            s = s * s * (3 - 2 * s)  # smoothstep: 출발·도착에서 천천히
            d.ctrl[:7] = q_from + (q_to - q_from) * s
            d.ctrl[7] = grip
            mujoco.mj_step(self.m, d)
            if record is not None and every and i % every == 0:
                record()

    def finger_gap(self) -> float:
        d = self.scene.data
        return float(sum(d.qpos[self.m.jnt_qposadr[j]] for j in self.fingers))

    def plan(self, T_base_grasp: np.ndarray, q_start: np.ndarray, restarts: int = 8):
        """접근 전·잡기·들기 3자세의 관절 각도. IK가 안 풀리면 시작 자세를 조금씩 흔들어 다시 푼다 (결정적 난수)."""
        rng = np.random.default_rng(0)
        q_pre = None
        for k in range(restarts + 1):
            q0 = q_start if k == 0 else q_start + rng.normal(0, 0.5, 7)
            q_pre = self.ik(G.hand_from_grasp(T_base_grasp, PRE_GRASP), q0)
            if q_pre is not None:
                break
        if q_pre is None:
            return None
        q_grasp = self.ik(G.hand_from_grasp(T_base_grasp), q_pre)
        if q_grasp is None:
            return None
        T_lift = T_base_grasp.copy()
        T_lift[2, 3] += LIFT
        q_lift = self.ik(G.hand_from_grasp(T_lift), q_grasp)
        if q_lift is None:
            return None
        # 경유점: 접근 전 자세의 15 cm 위. 관절 공간 직선 이동이 다른 물체를 쓸고 지나가는 것을 줄인다.
        T_up = G.hand_from_grasp(T_base_grasp, PRE_GRASP)
        T_up[2, 3] += 0.15
        q_up = self.ik(T_up, q_pre)
        return q_up, q_pre, q_grasp, q_lift

    def run(self, obj: PlacedObject, cands: list[G.GraspCandidate], T_base_obj_est: np.ndarray,
            record=None, every: int = 0) -> GraspResult:
        """추정 자세 T_base_obj_est로 잡을 자리를 골라 실행한다. 장면은 호출 전에 reset 되어 있어야 한다."""
        d = self.scene.data
        q_home = d.qpos[self.qadr].copy()
        self.kin.qpos[:] = d.qpos
        mujoco.mj_kinematics(self.m, self.kin)
        hand_x = self.hand_pose(self.kin)[:3, 0]
        options = G.choose_grasps(cands, T_base_obj_est, hand_yaw_ref=hand_x)
        if not options:
            return GraspResult(False, "no_candidate")
        plan, blocked = None, False
        for T, c in options:
            plan = self.plan(T, q_home)
            if plan is None:
                continue
            q_up, q_pre, q_grasp, _ = plan
            path = [q_home] + ([q_up] if q_up is not None else []) + [q_pre, q_grasp]
            if self.path_collides(path, obj):
                plan, blocked = None, True
                continue
            break
        if plan is None:
            # blocked: 손이 들어갈 길이 이웃 물체·책상에 막힘 / ik_fail: 팔이 닿지 않는 자세
            return GraspResult(False, "blocked" if blocked else "ik_fail")
        tilt = float(np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1))))
        q_up, q_pre, q_grasp, q_lift = plan
        z0 = float(d.xpos[obj.body_id][2])
        bad0 = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number
        self._grasp_physics(True)
        try:
            if q_up is not None:
                self._move(q_home, q_up, OPEN, 1.0, record, every)
                self._move(q_up, q_pre, OPEN, 1.0, record, every)
            else:
                self._move(q_home, q_pre, OPEN, 1.5, record, every)
            self._move(q_pre, q_grasp, OPEN, 1.0, record, every)
            self._move(q_grasp, q_grasp, CLOSED, 0.8, record, every)
            self._move(q_grasp, q_lift, CLOSED, 1.5, record, every)
            self._move(q_lift, q_lift, CLOSED, 1.0, record, every)
        finally:
            self._grasp_physics(False)
        rise = float(d.xpos[obj.body_id][2]) - z0
        gap = self.finger_gap()
        if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > bad0 or not np.isfinite(d.qpos).all():
            # 시뮬레이션이 터짐(팔이 물체를 책상에 세게 짓누르는 경우 등). 성공률 계산에서 따로 센다.
            self.recover()
            return GraspResult(False, "sim_error", c.label, 0.0, 0.0, tilt)
        if rise >= SUCCESS_RISE:
            outcome = "success"
        elif gap < 0.004:
            outcome = "empty"  # 손가락이 끝까지 닫힘: 아무것도 못 잡음
        else:
            outcome = "dropped"  # 무언가 잡았지만 물체가 충분히 올라오지 않음 (미끄러짐·다른 물체·걸림)
        return GraspResult(outcome == "success", outcome, c.label, rise, gap, tilt)

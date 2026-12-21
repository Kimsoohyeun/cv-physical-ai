# cv-physical-ai

> 컴퓨터 비전 + 피지컬 AI 포트폴리오 · Computer Vision & Physical AI Portfolio

카메라로 세상을 보고(perception), 그 정보로 로봇이 행동하도록(action) 만드는 과정을 직접 구현한 프로젝트 모음입니다.
모든 실험은 **같은 장면·같은 채점 코드로 여러 방법을 비교**하고, 수치와 그림·영상으로 결과를 남깁니다.

![프로젝트 A: 네 물체 잡기](docs/images/project_a/project_a_grasps.gif)

## 👤 About
- 이름: 김수현
- 관심 분야: 컴퓨터 비전, 로봇 인지(robot perception), 피지컬 AI
- 주 언어: Python
- 연락처: (이메일 / LinkedIn / 블로그 추가)

## 🗂 Projects

| # | 프로젝트 | 핵심 기술 | 상태 |
|---|----------|-----------|------|
| A | [RGB-D 6D 포즈 추정 → 로봇 잡기 검증](src/cv_physical_ai/pose_grasp/README.md) | MuJoCo, ICP(직접 구현), FoundationPose, IK, Docker/WSL GPU | ✅ 완료 (2026-12, 시뮬레이션) |
| B | 깊이 카메라 기반 보행 강화학습 (teacher → student 증류, sim2sim) | Isaac Lab, PPO, ONNX | 계획 (2027-03~) |
| C | Real2Sim: 휴대폰 영상 → 3D 가우시안 스플래팅 → 장면 그래프 → 시뮬레이터 자산 | gsplat, open-vocabulary 인식, MJCF/USD | 계획 (2027-01~) |

---

## A. RGB-D 6D 포즈 추정 → 로봇 잡기 검증 (MuJoCo)

> **질문:** 6D 포즈 추정이 "더 정확하다"는 것이, 로봇이 물체를 **실제로 잡는 데** 얼마나 차이를 만드는가?

![프로젝트 A 흐름](docs/images/project_a/project_a_overview.png)

책상 위에 무작위로 놓인 YCB 물체를 RGB-D 카메라로 보고 6D 자세를 추정한 뒤, 그 자세로 Franka 팔이 물체를 집어 듭니다.
같은 100개 장면에서 **정답 자세 / ICP(직접 구현) / FoundationPose(최신 모델)** 를 같은 채점 코드로 비교했습니다.
전체 영상(43초): [`project_a_demo.mp4`](docs/images/project_a/project_a_demo.mp4)

| | ICP (직접 구현, CPU) | FoundationPose (GPU) | 정답 자세 |
| --- | --- | --- | --- |
| 회전 10° 넘게 틀림 (대칭 고려, 깊이 노이즈 0 / 5 mm) | 18 / 28% | 1 / 1% | – |
| 물체 1개 추정 시간 | 0.3~0.5 s | 2.9 s | – |
| **잡기 성공률** (물체 193개, 노이즈 0 / 5 mm) | **93 / 93%** | **96 / 96%** | **96%** |

**발견**
1. FoundationPose로 잡으면 정답 자세와 성공률이 같고, 깊이 노이즈 5 mm에도 흔들리지 않습니다.
2. ICP의 회전 오류(18~28%)는 잡기 실패(3%p 차이)로 그대로 이어지지 않았습니다. 큰 회전 오류의 대부분은 상자의 180° 뒤집힘이라
   평행 그리퍼에게는 같은 모양이었고, 90° 넘게 틀린 추정의 83%도 잡혔습니다.
   → **포즈 정확도 지표만 보면 로봇 작업에 주는 영향을 과대평가할 수 있습니다.**
3. ICP가 실제로 잡기를 망친 경우는 넘어진 상자("서 있다" 초기값 가정이 깨짐)와 많이 가려진 물체였습니다.

<table><tr>
<td><img src="docs/images/project_a/week3_compare_seed0092.png" alt="자세 추정 비교"></td>
</tr><tr>
<td><img src="docs/images/project_a/week4_grasp_icp_vs_fp.gif" alt="ICP vs FoundationPose 잡기"></td>
</tr></table>

**직접 만든 것:** MuJoCo 장면·RGB-D 렌더링(OpenCV 카메라 규칙), 점군 역투영, 점-점 ICP(Kabsch SVD), 포즈 지표(ADD/ADD-S, 대칭 고려 회전 오차),
CAD 기반 파지 후보, 감쇠 최소제곱 IK, 경로 충돌 검사, 잡기 판정, 평가·그림·영상 스크립트, 테스트 28개.
FoundationPose는 공식 모델을 노트북 GPU(RTX 4070 Laptop, Docker/WSL2)에서 돌려 같은 장면에 붙였습니다.

방법·주차별 기록·배운 점·한계: [프로젝트 A README](src/cv_physical_ai/pose_grasp/README.md) · 원자료: [`results/project_a/`](results/project_a/)

---

## 🧱 Repository Structure
```
.
├── src/cv_physical_ai/
│   ├── pose_grasp/   # 프로젝트 A: 장면, 렌더링, 점군, ICP, 지표, 평가, 잡기 (README 포함)
│   └── utils/        # 시드 고정 등
├── configs/          # 실험 설정 (pose_grasp_scene.yaml)
├── scripts/          # 데이터 생성·평가·그림·영상 스크립트
├── results/          # 평가 결과 (jsonl 건별 기록 + 요약 표)
├── docs/
│   ├── images/       # 설명·결과 그림, GIF, 데모 영상
│   └── project_a/    # 절차서 (FoundationPose 노트북 실행)
├── data/             # 로컬 데이터: 장면, YCB 모델 (git 제외)
└── tests/            # 단위 테스트 (하드웨어·GPU 불필요)
```

## 🚀 Getting Started
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie ext/mujoco_menagerie
python scripts/download_ycb.py          # YCB 물체 모델 → data/ycb
MUJOCO_GL=egl pytest -q
```
프로젝트 A 재현 순서(장면 생성 → ICP → FoundationPose → 잡기 → 그림·영상)는 [프로젝트 A README](src/cv_physical_ai/pose_grasp/README.md)에 있습니다.

## 🛠 Tech Stack
Python · NumPy · SciPy · MuJoCo · OpenCV · Matplotlib · PyTorch(FoundationPose) · Docker / WSL2 · pytest · ruff
(B·C에서 추가 예정: Isaac Lab, gsplat, ONNX)

## License
MIT

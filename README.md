# cv-physical-ai

> 컴퓨터 비전 + 피지컬 AI 포트폴리오 · Computer Vision & Physical AI Portfolio

카메라로 세상을 보고(perception), 그 정보로 로봇이 행동하도록(action) 만드는 과정을 직접 구현한 프로젝트 모음입니다.
모든 실험은 같은 장면·같은 채점 코드로 여러 방법을 비교하고, 수치와 그림으로 결과를 남깁니다.

## 👤 About
- 이름: 김수현
- 관심 분야: 컴퓨터 비전, 로봇 인지(robot perception), 피지컬 AI
- 주 언어: Python
- 연락처: (이메일 / LinkedIn / 블로그 추가)

## 🗂 Projects

| # | 프로젝트 | 핵심 기술 | 상태 | 링크 |
|---|----------|-----------|------|------|
| A | RGB-D 6D 포즈 추정 → 파지 포즈 → MuJoCo에서 Franka로 잡기 검증 | MuJoCo, YCB, ICP(직접 구현), FoundationPose, Docker/WSL GPU | **완료** (2026-12) | [README](src/cv_physical_ai/pose_grasp/README.md) |
| B | 깊이 카메라 기반 보행 강화학습 (teacher → student 증류, sim2sim) | Isaac Lab, PPO, ONNX | 계획 | – |
| C | Real2Sim: 휴대폰 영상 → 3D 가우시안 스플래팅 → 3D 장면 그래프 → 시뮬레이터 자산 | gsplat, open-vocabulary 인식, MJCF/USD | 계획 | – |

### A. 결과 요약
![프로젝트 A 흐름](docs/images/project_a/project_a_overview.png)

전체 영상(43초): [`project_a_demo.mp4`](docs/images/project_a/project_a_demo.mp4)

같은 100개 장면(물체 300개)에서 두 가지 6D 포즈 추정 방법을 같은 기준으로 채점했습니다.

![ICP vs FoundationPose](docs/images/project_a/week3_compare_seed0092.png)

| 방법 | 회전이 10도 넘게 틀린 비율 (대칭 고려, 깊이 노이즈 0 / 2 / 5 mm) | 표면 맞춤 통과율 (ADD-S) | 물체 1개당 시간 |
| --- | --- | --- | --- |
| ICP (직접 구현, CPU) | 18 / 20 / 28% | 98~99% | 0.3~0.5 s |
| FoundationPose (GPU, RTX 4070 Laptop) | 1 / 1 / 1% | 100% | 2.9 s |

- 깊이 모양만 보는 ICP는 머스터드 병의 앞뒤처럼 모양이 비슷한 자세를 구분하지 못합니다. RGB 무늬까지 비교하는 FoundationPose는 회전 오류를 1%로 줄였고, 깊이 노이즈에도 거의 흔들리지 않았습니다. 대신 8~9배 느립니다.

**4주차: 추정 자세로 실제로 잡기** (MuJoCo, Franka, 물체 193개 × 5조건 = 965번)

![ICP vs FoundationPose 잡기](docs/images/project_a/week4_grasp_icp_vs_fp.gif)

| 자세 | 정답 | ICP (노이즈 0 / 5 mm) | FoundationPose (노이즈 0 / 5 mm) |
| --- | --- | --- | --- |
| 잡기 성공률 | 96% | 93 / 93% | 96 / 96% |

- FoundationPose 자세로 잡으면 정답 자세와 성공률이 같습니다. ICP의 실패는 넘어진 상자와 많이 가려진 물체에서 나왔습니다.
- 회전 오차가 90° 넘게 틀린 추정도 83%는 잡혔습니다. 대부분 상자의 180° 뒤집힘이라 평행 그리퍼에게는 같은 모양이기 때문입니다.
  포즈 정확도 숫자만으로는 로봇 작업에 미치는 영향을 과대평가할 수 있다는 점을 확인했습니다.
- 자세한 표와 그림: [프로젝트 A README](src/cv_physical_ai/pose_grasp/README.md), 원자료: [`results/project_a/`](results/project_a/)

| 주차 | 내용 | 상태 |
| --- | --- | --- |
| 1 | MuJoCo 장면(책상 + Franka + YCB 6종) + RGB-D·마스크·정답 포즈 생성 | 완료 |
| 2 | ICP 기준선 + 포즈 오차 지표(회전·중심·ADD/ADD-S) | 완료 |
| 3 | FoundationPose를 같은 장면·같은 채점으로 비교 (노트북 GPU, Docker) | 완료 |
| 4 | 추정 포즈로 파지 포즈 계산 + 잡기 실험 (정답 / ICP / FoundationPose) | 완료 |
| 5 | 정리·잡기 영상 | 완료 |

## 🧱 Repository Structure
```
.
├── src/cv_physical_ai/
│   ├── pose_grasp/   # 프로젝트 A: 장면, 렌더링, 점군, ICP, 지표, 평가, 잡기 (README 포함)
│   ├── perception/   # (공용, 예정)
│   ├── robotics/     # (공용, 예정)
│   └── utils/        # 시드 고정 등
├── configs/          # 실험 설정 (pose_grasp_scene.yaml)
├── scripts/          # 데이터 생성·평가·그림 스크립트
├── results/          # 평가 결과 (jsonl 건별 기록 + 요약 표)
├── docs/
│   ├── images/       # 설명·결과 그림 (PNG, GIF)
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
프로젝트 A 전체 재현 순서(장면 생성 → ICP → FoundationPose → 그림)는 [프로젝트 A README](src/cv_physical_ai/pose_grasp/README.md)에 있습니다.

## 🛠 Tech Stack
Python · NumPy · SciPy · MuJoCo · OpenCV · Matplotlib · PyTorch(FoundationPose) · Docker / WSL2 · pytest · ruff
(예정: Isaac Lab, gsplat, ONNX)

## 📈 Roadmap
- [x] A 1~3주차: 장면·데이터 생성, ICP 기준선, FoundationPose 비교
- [x] A 4주차: 파지 포즈 + 잡기 실험 (965회)
- [x] A 5주차: 정리와 잡기 영상
- [ ] C: Real2Sim (2027년 1월 말 시작 예정)
- [ ] B: 깊이 카메라 보행 RL (2027년 3월 시작 예정)
- [ ] 기술 블로그 정리 글 연결

## License
MIT

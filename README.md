# cv-physical-ai

> 컴퓨터 비전 + 피지컬 AI 포트폴리오 · Computer Vision & Physical AI Portfolio

카메라로 세상을 보고(perception), 그 정보로 로봇이 행동하도록(action) 만드는 과정을 직접 구현한 프로젝트 모음입니다.

## 👤 About
- 이름: 김수현
- 관심 분야: 컴퓨터 비전, 로봇 인지(robot perception), 피지컬 AI
- 주 언어: Python
- 연락처: (이메일 / LinkedIn / 블로그 추가)

## 🗂 Projects

| # | 프로젝트 | 핵심 기술 | 상태 | 링크 |
|---|----------|-----------|------|------|
| 1 | (예) 객체 검출 + 6D 자세 추정 | YOLO, PnP, OpenCV | 계획 | `projects/01-...` |
| 2 | (예) 시뮬레이션 로봇 팔 Pick & Place | PyBullet / MuJoCo, 비전 기반 grasp | 계획 | `projects/02-...` |
| 3 | (예) 모방학습 / VLA 정책 실험 | LeRobot, PyTorch | 계획 | `projects/03-...` |

각 프로젝트 폴더에는 문제 정의, 접근 방법, 결과(수치 + 영상/GIF), 회고를 담은 README가 들어갑니다.

## 🧱 Repository Structure
```
.
├── src/cv_physical_ai/          # 공용 파이썬 패키지
│   ├── perception/   # 검출, 분할, 깊이, 자세 추정
│   ├── robotics/     # 제어, 시뮬레이션, 정책
│   └── utils/        # 시드 고정, 시각화, 로깅
├── projects/         # 프로젝트별 코드와 README
├── notebooks/        # 실험·분석 노트북
├── configs/          # 실험 설정 파일
├── scripts/          # 학습·평가 실행 스크립트
├── data/             # 로컬 데이터 (git 제외)
├── docs/             # 그림, 결과 자료
└── tests/            # 단위 테스트
```

## 🚀 Getting Started
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"        # 딥러닝까지: pip install -e ".[dev,dl]"
pytest
```

## 🛠 Tech Stack
Python · PyTorch · OpenCV · NumPy · (추가 예정: ROS 2, MuJoCo/PyBullet, LeRobot)

## 📈 Roadmap
- [ ] 프로젝트 1 완성 및 결과 영상 추가
- [ ] 프로젝트 2 완성
- [ ] 프로젝트 3 완성
- [ ] 기술 블로그 정리 글 연결

## License
MIT

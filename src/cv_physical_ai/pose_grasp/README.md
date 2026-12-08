# 프로젝트 A: RGB-D 6D 포즈 + 파지 포즈 → MuJoCo 파지 검증

카메라 RGB-D → 물체 마스크 → 6D 포즈 추정(ICP / FoundationPose) → 파지 포즈 → Franka로 잡기 → 성공 판정.
같은 100개 시드 장면에서 정답 포즈 / ICP / FoundationPose 세 조건의 포즈 오차와 잡기 성공률을 비교한다.

## 진행 상황
| 주차 | 내용 | 상태 |
| --- | --- | --- |
| 1 | 장면(책상 + Franka + YCB 6종, 시드 배치) + RGB-D·마스크·정답 포즈 저장 | 완료 (테스트 8개 통과) |
| 2 | ICP 기준선 + 포즈 오차 지표(회전·이동·ADD-S) | 예정 |
| 3 | FoundationPose | 예정 |
| 4 | 파지 포즈 + 100회 잡기 실험 | 예정 |
| 5 | 정리·영상 | 예정 |

## 노트북에서 돌리기 (Ubuntu / WSL, GPU 불필요)
```bash
pip install -e ".[dev]"   # 또는 pip install mujoco numpy scipy pyyaml pillow pytest
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie ext/mujoco_menagerie
python scripts/download_ycb.py                       # data/ycb, 약 60 MB
MUJOCO_GL=egl python -m pytest tests -q             # 좌표 규칙 검사
MUJOCO_GL=egl python scripts/generate_pose_dataset.py --seeds 0 100 --out data/pose_scenes
```
`MUJOCO_GL=egl`이 안 되면 `glfw`(화면 있는 PC)로 바꾼다. 100장면은 CPU 렌더링으로 약 20초.

## 좌표 규칙 (면접에서 설명할 부분)
- `T_a_b`: b 좌표계의 점을 a 좌표계로 옮기는 4x4 행렬. 길이 m.
- 카메라는 OpenCV 규칙(x 오른쪽, y 아래, z 앞). MuJoCo 카메라(-z 앞, y 위)에서 `diag(1,-1,-1)`로 바꾼다.
- 물체 좌표계 = YCB `textured.obj` 파일 좌표계 (`test_body_frame_equals_obj_file_frame`).
- 내부값: `f = (H/2) / tan(fovy/2)`, 주점 `((W-1)/2, (H-1)/2)`. Astra S와 같게 640x480, 수직 화각 49.5도.
- 검증: 깊이를 K로 역투영하고 `T_cam_obj`의 역으로 옮기면 CAD 표면에 붙는다 (중앙값 약 1 mm).

## 데이터 형식 (`data/pose_scenes/seed_XXXX/`)
`rgb.png`, `depth.png`(uint16, 0.1 mm 단위), `mask.png`(0 = 배경, k = k번 물체), `meta.json`(K, T_world_cam, 물체별 T_cam_obj·보이는 픽셀 수).

# 프로젝트 A: RGB-D 6D 포즈 + 파지 포즈 → MuJoCo 파지 검증

카메라 RGB-D → 물체 마스크 → 6D 포즈 추정(ICP / FoundationPose) → 파지 포즈 → Franka로 잡기 → 성공 판정.
같은 100개 시드 장면에서 정답 포즈 / ICP / FoundationPose 세 조건의 포즈 오차와 잡기 성공률을 비교한다.

## 진행 상황
| 주차 | 내용 | 상태 |
| --- | --- | --- |
| 1 | 장면(책상 + Franka + YCB 6종, 시드 배치) + RGB-D·마스크·정답 포즈 저장 | 완료 (테스트 8개 통과) |
| 2 | ICP 기준선 + 포즈 오차 지표(회전·중심·ADD/ADD-S) | 완료 (테스트 16개, 300건 × 노이즈 3조건) |
| 3 | FoundationPose (같은 장면·같은 채점) | 완료 (노트북 RTX 4070 Laptop, 900건, [절차서](../../../docs/project_a/foundationpose_laptop.md)) |
| 4 | 파지 포즈 + 100회 잡기 실험 | 예정 |
| 5 | 정리·영상 | 예정 |

![시드 0 장면](../../../docs/images/project_a/week1_scene_seed0.png)

## 2주차 결과: ICP 기준선 (정답 마스크 사용)
![depth와 마스크](../../../docs/images/project_a/week2_depth_mask.png)
![ICP 전후](../../../docs/images/project_a/week2_icp_topdown.png)

방법: 마스크 픽셀의 depth를 K로 역투영 → 5 mm 다운샘플·이상점 제거 → "물체가 책상 위에 서 있다"고 보고
yaw 12개(30도 간격)로 시작하는 점-점 ICP(직접 구현, Kabsch SVD) → inlier 비율이 가장 높은 결과 선택.
100장면 × 물체 3개 = 300건, depth 노이즈 σ 0 / 2 / 5 mm. 추정 1건 중앙값 0.3~0.5 s (CPU).
아래 숫자는 3주차에 노트북에서 저장된 같은 장면으로 다시 돌린 결과다 (처음 클라우드 결과와 1~2%p 차이).

| 노이즈 σ | ADD-S 통과율 (지름 10%) | ADD-S 중앙값 | 회전 오차 중앙값 | 회전 오차 10도 초과 | 중심 오차 중앙값 |
| --- | --- | --- | --- | --- | --- |
| 0 mm | 99% | 1.1 mm | 1.1° | 25% | 0.6 mm |
| 2 mm | 98% | 1.3 mm | 1.3° | 28% | 0.8 mm |
| 5 mm | 98% | 1.8 mm | 3.0° | 39% | 1.5 mm |

물체별 표: [`results/project_a/icp_summary.md`](../../../results/project_a/icp_summary.md), 건별 기록: `icp_eval.jsonl`.

읽는 법
- **ADD-S 통과율은 높지만 회전 오차 10도 초과가 25~39%다.** 캔(토마토 37~61%)과 머스터드(44~57%)는 겉모양이 거의
  대칭이라 축 회전이나 앞뒤 뒤집힘을 depth만으로 구분하기 어렵다. ADD-S는 이것을 벌점 없이 넘긴다.
  잡기에서는 캔은 괜찮지만, 손잡이·라벨 방향이 중요한 물체에서는 문제가 된다 → 4주차에 "포즈 오차 vs 잡기 성공"으로 확인.
- **ADD-S 실패 15건(900건 중 2%)은 두 종류다.** (1) 크래커 상자가 넘어져 누운 장면(시드 2, 11, 17, 29): "서 있다" 가정으로 만든 초기값이 맞지 않아
  inlier 0.8 근처에서 멈춘다. (2) 많이 가려진 물체(시드 27 설탕 상자 602 px, 시드 46 햄 캔): 보이는 면이 작아 다른 자세와 구분이 안 된다.
- 노이즈 5 mm에서도 중심 위치는 1.5 mm로 버틴다. 다운샘플(5 mm 칸 평균)이 노이즈를 평균내기 때문이다.
- 이 숫자는 정답 마스크를 쓴 상한선이다. 실제로는 마스크도 추정해야 한다 (SAM 2, 이후).

## 3주차: FoundationPose
![FoundationPose 3단계](../../../docs/images/project_a/week3_foundationpose_idea.png)

같은 RGB-D·마스크·CAD를 주고 (1) 모든 방향 가설 수백 개 → (2) 렌더링해서 입력과 비교하며 신경망으로 다듬기
→ (3) 점수로 하나 선택. ICP와 다르게 RGB 무늬를 보고, "서 있다" 가정이 없다.
GPU가 필요해서 노트북 Docker 컨테이너에서 `scripts/eval_foundationpose.py`로 돌린다.
두 방법은 저장된 같은 장면 파일과 같은 시드의 depth 노이즈를 쓰고, `evaluation.py`의 같은 함수로 채점한다.

### 3주차 결과: ICP vs FoundationPose (정답 마스크, 100장면 × 3물체 × 노이즈 3조건)
![비교 그림](../../../docs/images/project_a/week3_compare_seed0092.png)
![장면 20개](../../../docs/images/project_a/week3_compare.gif)

| 방법 | 노이즈 σ | ADD-S 통과율 | 회전 오차 중앙값 | 회전 10도 초과 | 회전 10도 초과 (대칭 고려) | 물체 1개당 시간 |
| --- | --- | --- | --- | --- | --- | --- |
| ICP (CPU) | 0 / 2 / 5 mm | 99 / 98 / 98% | 1.1 / 1.3 / 3.0° | 25 / 28 / 39% | 18 / 20 / 28% | 0.31 / 0.37 / 0.53 s |
| FoundationPose (GPU) | 0 / 2 / 5 mm | 100 / 100 / 100% | 0.7 / 0.6 / 0.7° | 1 / 1 / 1% | 1 / 1 / 1% | 2.9 s |

![물체별](../../../docs/images/project_a/week3_rot_error_by_object.png)
![정확도와 속도](../../../docs/images/project_a/week3_accuracy_vs_speed.png)

표 전체: [`results/project_a/compare_summary.md`](../../../results/project_a/compare_summary.md),
물체별: `foundationpose_summary.md`, 건별 기록(추정 포즈 `T_est` 포함): `*_eval.jsonl`.

읽는 법
- **회전을 크게 틀리는 비율이 18~28% → 1%로 줄었다.** ICP는 depth 모양만 보므로 머스터드 병의 앞뒤(180도)처럼
  모양이 비슷한 자세를 구분하지 못한다. FoundationPose는 RGB 무늬(라벨)까지 렌더링해서 비교하므로 구분한다.
- **depth 노이즈에 거의 영향을 받지 않는다** (ICP는 노이즈 5 mm에서 28%로 나빠짐).
- **대신 8~9배 느리다** (물체 1개 2.9 s, GPU 메모리 최대 4.3 GB). 실시간 추적은 첫 프레임만 register하고
  이후는 track 모드(공식 저장소 기준 훨씬 빠름, 미측정)를 쓰는 것이 일반적이다.
- **"대칭 고려"**: 토마토 캔은 둥글어서 자기 축 둘레로 돌아간 것은 겉모양도 잡는 법도 같다. 그래서 캔은 축 방향 오차만
  센다 (`metrics.rotation_error_sym_deg`). 이렇게 세면 ICP의 캔 오류는 0%가 되고, 남는 오류는 대부분 머스터드 앞뒤 뒤집힘이다.
- ADD-S 중앙값·중심 오차는 두 방법이 비슷하다 (1~2 mm). 차이는 "방향"에서 난다 → 4주차에 잡기 성공률로 확인.
- FoundationPose 실패 7건은 모두 머스터드 병의 앞뒤 뒤집힘(약 180도)이다 (예: 위 그림 시드 92 오른쪽).

## 노트북에서 돌리기 (Ubuntu / WSL, GPU 불필요)
```bash
pip install -e ".[dev]"   # 또는 pip install mujoco numpy scipy pyyaml pillow pytest
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie ext/mujoco_menagerie
python scripts/download_ycb.py                       # data/ycb, 약 60 MB
MUJOCO_GL=egl python -m pytest tests -q             # 좌표 규칙 검사
MUJOCO_GL=egl python scripts/generate_pose_dataset.py --seeds 0 100 --out data/pose_scenes
MUJOCO_GL=egl python scripts/eval_icp.py --seeds 0 100 --noise-mm 0 2 5   # CPU 약 8분
MUJOCO_GL=egl python scripts/make_figures_project_a.py                    # docs/images/project_a/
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

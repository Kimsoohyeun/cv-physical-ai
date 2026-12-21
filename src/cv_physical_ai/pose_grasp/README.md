# 프로젝트 A: RGB-D 6D 포즈 추정 → 로봇 잡기 검증 (MuJoCo)

> **질문:** 6D 포즈 추정이 "더 정확하다"는 것이, 로봇이 물체를 **실제로 잡는 데** 얼마나 차이를 만드는가?

![전체 흐름](../../../docs/images/project_a/project_a_overview.png)

![네 물체 잡기](../../../docs/images/project_a/project_a_grasps.gif)

전체 영상 (43초, 카메라 입력 → 자세 추정 → 잡기): [`project_a_demo.mp4`](../../../docs/images/project_a/project_a_demo.mp4)

## 한눈에 보기
- **무엇을:** 책상 위에 무작위로 놓인 YCB 물체 3개를 RGB-D 카메라로 보고, 6D 자세(위치 + 방향)를 추정한 뒤,
  그 자세로 Franka 팔이 물체를 집어 든다. 같은 100개 장면에서 **정답 자세 / ICP(직접 구현) / FoundationPose(최신 모델)**
  세 가지를 같은 채점 코드로 비교했다.
- **결과:**

  | | ICP (직접 구현, CPU) | FoundationPose (GPU) | 정답 자세 |
  | --- | --- | --- | --- |
  | 회전 10° 넘게 틀림 (대칭 고려, 노이즈 0 / 5 mm) | 18 / 28% | 1 / 1% | - |
  | 물체 1개 추정 시간 | 0.3~0.5 s | 2.9 s | - |
  | **잡기 성공률** (물체 193개, 노이즈 0 / 5 mm) | **93 / 93%** | **96 / 96%** | **96%** |

- **발견:**
  1. FoundationPose로 잡으면 정답 자세와 성공률이 같다. 깊이 노이즈 5 mm에도 흔들리지 않는다.
  2. ICP의 회전 오류(18~28%)가 잡기 실패(3%p 차이)로 그대로 이어지지 않는다. 큰 회전 오류의 대부분이 상자의 180° 뒤집힘이고,
     평행 그리퍼에게는 같은 모양이라 회전이 90° 넘게 틀린 추정의 83%도 잡혔다.
     **포즈 정확도 지표만 보면 로봇 작업에 주는 영향을 과대평가할 수 있다.**
  3. ICP가 실제로 잡기를 망친 경우는 넘어진 상자(“서 있다” 초기값 가정이 깨짐)와 많이 가려진 물체였다.
- **직접 만든 것:** MuJoCo 장면·RGB-D 렌더링(OpenCV 카메라 규칙), 점군 역투영, 점-점 ICP(Kabsch SVD),
  포즈 지표(ADD/ADD-S, 대칭 고려 회전 오차), CAD 기반 파지 후보, 감쇠 최소제곱 IK, 경로 충돌 검사, 잡기 판정, 평가·그림 스크립트,
  테스트 28개. FoundationPose는 공식 모델을 노트북 GPU(RTX 4070 Laptop, Docker/WSL)에서 돌려 같은 장면에 붙였다.
- **기술:** Python, NumPy/SciPy, MuJoCo, FoundationPose(PyTorch), Docker/WSL2, pytest, ruff

## 배운 점 (면접에서 이야기할 부분)
- **좌표 변환이 전부다.** `T_base_grasp = T_base_cam · T_cam_obj · T_obj_grasp` 한 줄에 카메라 규칙(OpenCV vs MuJoCo),
  YCB 메시 원점, 그리퍼 TCP 오프셋이 다 들어 있다. 각각을 테스트로 고정해 두니 뒤 단계가 흔들리지 않았다.
- **지표는 목적에 맞게.** ADD-S는 대칭을 봐주어 98%가 통과하지만 회전은 25%가 틀렸고, 반대로 회전 오류의 상당수는
  잡기에는 무해했다. "어떤 숫자가 로봇 작업 성공을 예측하는가"를 실험으로 확인하는 것이 중요했다.
- **시뮬레이터의 함정.** 충돌은 메시의 볼록 껍질로 계산된다(머그가 속이 찬 덩어리가 됨), 바닥 평면 아래 치워 둔 물체가
  튀어 올라 시뮬레이션이 터진다, menagerie 그리퍼는 쥐는 힘이 약 3 N뿐이다. 하나씩 원인을 찾아 고쳤다.
- **같은 조건 비교.** 장면을 파일로 저장해 노트북(GPU)과 클라우드(CPU)가 같은 입력을 쓰게 했고, 4주차에 같은 시드로
  다시 만든 장면이 저장된 정답 자세와 일치하는지 확인했다. 잡기용 물리 설정은 잡는 동안만 바꾸고 되돌린다(테스트로 확인).

## 범위와 한계
이 프로젝트는 **시뮬레이션(MuJoCo) 안에서 끝까지 검증하는 것**을 범위로 잡고 마무리했다.
- 마스크는 정답 마스크를 썼다. 실제 파이프라인에서는 SAM 2 같은 분할 모델이 그 자리에 들어간다.
- 잡기 실험은 위에서 잡기만, 물체 4종(머그·머스터드 제외)이다. 볼록 분해 충돌(CoACD)과 옆에서 잡기를 넣으면 6종 모두 가능하다.
- FoundationPose는 첫 프레임 등록(register)만 썼다. 연속 영상에서는 track 모드로 훨씬 빠르게 쓸 수 있다(미측정).
- 실물 카메라·로봇으로 옮기는 Sim-to-Real은 범위 밖이다.

## 주차별 기록
| 주차 | 내용 | 상태 |
| --- | --- | --- |
| 1 | 장면(책상 + Franka + YCB 6종, 시드 배치) + RGB-D·마스크·정답 포즈 저장 | 완료 (테스트 8개 통과) |
| 2 | ICP 기준선 + 포즈 오차 지표(회전·중심·ADD/ADD-S) | 완료 (테스트 16개, 300건 × 노이즈 3조건) |
| 3 | FoundationPose (같은 장면·같은 채점) | 완료 (노트북 RTX 4070 Laptop, 900건, [절차서](../../../docs/project_a/foundationpose_laptop.md)) |
| 4 | 파지 포즈 + 잡기 실험 (정답 / ICP / FoundationPose) | 완료 (965회 잡기, CPU 약 5분) |
| 5 | 정리·영상 (흐름 그림, 43초 영상, 잡기 GIF, 이 README) | 완료 |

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

## 4주차 결과: 추정 자세로 실제로 잡기
![4주차 흐름](../../../docs/images/project_a/week4_grasp_idea.png)
![ICP vs FoundationPose 잡기](../../../docs/images/project_a/week4_grasp_icp_vs_fp.gif)

방법 (`grasp.py`, `execute.py`, `scripts/eval_grasp.py`)
- **잡을 자리 (T_obj_grasp):** CAD 메시에서 물체 좌표축 6방향마다, 끝면에서 3 cm 들어간 단면의 폭이 75 mm 이하인 축으로
  닫는 후보를 만든다. 실행할 때는 추정 자세로 로봇 기준으로 옮겨(`T_base_grasp = T_base_cam · T_cam_obj · T_obj_grasp`)
  위에서 내려가는(기울기 ≤ 40°) 후보만 쓴다.
- **팔 움직임:** 감쇠 최소제곱 역기구학(IK)으로 경유점(15 cm 위) → 접근 전(10 cm 위) → 잡기 → 들기(15 cm) 관절 각도를 구하고,
  실행 전에 경로가 책상·이웃 물체와 겹치는지 검사한다(깊이 영상으로 장애물을 보는 단계에 해당).
- **판정:** 들어 올리고 1초 뒤 물체가 10 cm 이상 올라가 있으면 성공.
- **물리 설정:** 잡는 동안만 YCB 실제 질량과 실물 Franka에 가까운 파지력(그리퍼 kp 2000)을 쓰고, 끝나면 되돌린다
  (장면 배치가 3주차와 똑같이 재현되도록).
- **제외한 물체:** 머그(MuJoCo가 볼록 껍질로 충돌을 계산해 속이 찬 9 cm 덩어리가 됨, 그리퍼 최대 8 cm)와
  머스터드(위에서는 기울어진 뚜껑만 잡혀 정답 자세로도 빠짐). 그래서 4종, 193개 물체 × 5조건.

| 조건 | 깊이 노이즈 | 잡기 성공률 | 헛잡음 | 경로 막힘 | 잡을 자리 없음 |
| --- | --- | --- | --- | --- | --- |
| 정답 자세 | - | **96%** | 2 | 6 | 0 |
| ICP | 0 / 5 mm | **93 / 93%** | 4 / 5 | 7 / 7 | 2 / 2 |
| FoundationPose | 0 / 5 mm | **96 / 96%** | 1 / 1 | 6 / 6 | 0 / 0 |

![조건별 성공률](../../../docs/images/project_a/week4_grasp_success.png)
![회전 오차 대 성공](../../../docs/images/project_a/week4_rot_error_vs_success.png)

표 전체: [`results/project_a/grasp_summary.md`](../../../results/project_a/grasp_summary.md), 건별 기록: `grasp_eval.jsonl`.

읽는 법
- **FoundationPose 자세로 잡으면 정답 자세로 잡을 때와 성공률이 같다(96%).** 정답 자세로 성공한 물체 중 FoundationPose 자세로
  실패한 경우가 한 건도 없다. 남은 4%는 잡기 계획 쪽 한계(이웃 물체에 막힌 경로, 캔 헛잡음)다.
- **ICP는 93%로 3%p 낮다.** 정답 자세로는 잡혔는데 ICP 자세로 실패한 14건(노이즈 0·5 mm 합계)은 2주차에 찾은 ICP 약점과 겹친다: 크래커 상자
  (시드 2, 11, 17, 29, 53, 대부분 넘어져 누운 장면)와 많이 가려진 물체(시드 27 설탕 상자, 46 햄 캔, 5 햄 캔).
- **회전 오차가 크다고 늘 실패하지는 않는다.** 대칭 고려 회전 오차 90° 이상인 추정 63건 중 83%가 성공했다. 대부분 상자가
  180° 뒤집힌 경우라, 평행 그리퍼의 두 손가락에게는 같은 모양이기 때문이다. 3주차의 "회전 10° 초과 18~28%"가
  잡기 실패 18~28%로 이어지지 않는 이유다. → 포즈 정확도 지표만 보면 로봇 작업에 미치는 영향을 과대평가할 수 있다.
- **한계:** ICP가 가장 많이 틀린 머스터드(앞뒤 뒤집힘)는 잡기 실험에서 빠졌다. 옆에서 잡기나 볼록 분해 충돌 모양을 넣으면
  다시 넣을 수 있다. 마스크는 여전히 정답 마스크다.

```bash
MUJOCO_GL=egl python scripts/eval_grasp.py --seeds 0 100          # CPU 약 5분, 이어서 돌리기 가능
MUJOCO_GL=egl python scripts/make_figures_week4.py                # 성공률 그림 + 잡기 GIF
python scripts/make_figure_week4_idea.py --scenes data/pose_scenes  # 4주차 설명 그림
```

## 영상·그림 다시 만들기
```bash
MUJOCO_GL=egl python scripts/make_video_project_a.py   # project_a_demo.mp4, project_a_grasps.gif, project_a_overview.png (CPU 약 4분, ffmpeg 필요)
```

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

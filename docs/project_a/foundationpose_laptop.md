# FoundationPose를 노트북에서 돌리기 (3주차)

노트북: RTX 4070 Laptop 8 GB, Windows + WSL2 Ubuntu 22.04. 명령은 모두 **WSL 터미널**에서 친다 (Windows PowerShell 아님).
GPU가 필요한 것은 6~7단계뿐이다. 나머지는 CPU로 돈다.

전체 흐름
1. 장면 100개를 파일로 저장한다 (CPU, 약 20초)
2. 같은 파일로 ICP를 다시 돌린다 (CPU, 약 8분) → ICP와 FoundationPose가 **완전히 같은 입력**을 쓴다
3. FoundationPose Docker 컨테이너에서 같은 파일로 포즈를 추정하고 같은 기준으로 채점한다
4. `results/project_a/compare_summary.md`에 두 방법이 나란히 나온다

> 확인 안 된 것: 8 GB에서 메모리가 충분한지, WSL에서 `run_container.sh`가 그대로 도는지.
> 처음엔 반드시 5단계(1장면 연기 시험)부터 한다.

---

## 0. GPU가 WSL에서 보이는지
```bash
nvidia-smi          # 4070 Laptop GPU와 드라이버 버전이 나오면 OK
```
안 나오면 Windows에 최신 NVIDIA 드라이버를 설치한다 (WSL 안에는 드라이버를 깔지 않는다).

## 1. Docker가 GPU를 쓸 수 있는지
둘 중 하나: **Docker Desktop**(설정 → Resources → WSL integration에서 Ubuntu 켜기) 또는 WSL 안의 Docker Engine + NVIDIA Container Toolkit.
```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```
컨테이너 안에서도 GPU 표가 나오면 OK.

## 2. 이 저장소 준비 (WSL, CPU)
```bash
cd ~ && git clone https://github.com/Kimsoohyeun/cv-physical-ai && cd cv-physical-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie ext/mujoco_menagerie
python scripts/download_ycb.py
MUJOCO_GL=egl python -m pytest -q            # 21 passed 정도 (egl이 안 되면 MUJOCO_GL=osmesa 또는 glfw)
```

## 3. 장면 100개 저장 + 같은 파일로 ICP (CPU)
```bash
MUJOCO_GL=egl python scripts/generate_pose_dataset.py --seeds 0 100 --out data/pose_scenes
python scripts/eval_icp.py --scenes data/pose_scenes --seeds 0 100 --noise-mm 0 2 5
```
`results/project_a/icp_eval.jsonl`이 이 노트북 기준으로 다시 만들어진다.

## 4. FoundationPose 받기 + 가중치
```bash
cd ~ && git clone https://github.com/NVlabs/FoundationPose && cd FoundationPose
```
가중치는 공식 README의 Google Drive 링크에서 받는다. 필요한 폴더 두 개를 `~/FoundationPose/weights/` 아래에 둔다.
```
weights/2023-10-28-18-33-37/   # refiner
weights/2024-01-11-20-02-45/   # scorer
```
(브라우저로 받거나 `pip install gdown` 후 `gdown --folder <링크>`. Drive 다운로드 제한에 걸리면 브라우저로.)

## 5. 컨테이너 시작 (RTX 40 계열용 이미지)
공식 README는 4090 같은 최신 GPU에 CUDA 12.1 이미지를 쓰라고 한다.
```bash
docker pull shingarey/foundationpose_custom_cuda121:latest
cd ~/FoundationPose
sed -i 's#foundationpose:latest#shingarey/foundationpose_custom_cuda121:latest#' docker/run_container.sh
bash docker/run_container.sh
```
- `xhost: command not found`가 나오면 `sudo apt install x11-xserver-utils` 후 다시 (추정: WSLg 환경).
- 컨테이너는 `/home`을 그대로 붙이므로 안에서도 `~/cv-physical-ai`가 보인다.

컨테이너 안에서 처음 한 번만:
```bash
bash build_all.sh
```
다음부터는 `docker start foundationpose && docker exec -it foundationpose bash`.

## 6. 1장면 연기 시험 (컨테이너 안)
```bash
cd ~/cv-physical-ai
python scripts/eval_foundationpose.py --fp-dir ~/FoundationPose --seeds 0 1 --noise-mm 0 \
    --out /tmp/fp_smoke
```
- 끝에 표가 나오고 `seed 0 완료 (… s, GPU 최대 … GB)`가 찍히면 성공.
- 다른 터미널에서 `nvidia-smi`로 메모리를 본다. 8 GB를 넘으면 `CUDA out of memory` 오류가 난다 → 7절.

## 7. 본 평가 (컨테이너 안)
```bash
python scripts/eval_foundationpose.py --fp-dir ~/FoundationPose --seeds 0 100 --noise-mm 0 2 5
```
- 900건(100장면 × 물체 3개 × 노이즈 3). 1건 1~3초로 보면 15~45분 (추정).
- 중간에 끊겨도 같은 명령을 다시 치면 끝난 건 건너뛰고 이어서 돈다.
- 결과: `results/project_a/foundationpose_eval.jsonl`, `foundationpose_summary.md`, `compare_summary.md`

## 8. 결과 올리기 (WSL)
```bash
cd ~/cv-physical-ai
git checkout -b project-a/week3-results
git add results/project_a/
git commit -m "Project A week 3: FoundationPose vs ICP results on the laptop"
git push -u origin project-a/week3-results
```
push한 뒤 Claude에게 알려 주면 표를 읽고 README 정리·PR을 한다.

## 막혔을 때
| 증상 | 할 일 |
| --- | --- |
| `CUDA out of memory` | 브라우저·다른 GPU 프로그램 끄고 다시. 그래도 안 되면 데스크톱(16 GB)에서 같은 절차 |
| `build_all.sh` 컴파일 오류 | 오류 마지막 30줄을 Claude에게 보낸다 |
| `docker: could not select device driver "" with capabilities: [[gpu]]` | 1단계(GPU용 Docker 설정)가 안 된 것 |
| 표의 FoundationPose 시간이 0.00 | 가짜가 아닌 실제 `estimater.py`를 읽는지 `--fp-dir` 경로 확인 |

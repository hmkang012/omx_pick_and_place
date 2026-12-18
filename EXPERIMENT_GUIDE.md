# ROBOTIS OMX 젠가 세로 쌓기 — 4가지 제어·학습 방식 비교 실험 가이드

이 문서는 팀원이 압축을 푼 뒤 **① 계산 방식(IK+FSM) · ② 순수 모방학습(Pure BC) · ③ 순수 강화학습(Pure SAC) · ④ 하이브리드(BC+SAC)** 4가지 방식을 시뮬레이션에서 바로 재현·비교하고, 이후 실제 ROBOTIS OMX로 확장하는 전체 절차를 정리한 가이드입니다.

---

## 0. 폴더 핵심 구성

```text
omx_pick_and_place/
├── EXPERIMENT_GUIDE.md         # [지금 보는 문서] 4가지 방식 실험 및 비교 가이드
├── README.md                   # 프로젝트 개요 및 구조 설명
├── requirements.txt            # 기본 MuJoCo 시뮬레이션 패키지
├── requirements-rl.txt         # 강화학습/모방학습(PyTorch, SB3, Gymnasium) 포함 전체 패키지
├── jenga_stack.py              # [메인] 손목 RGB 웹캠 + 젠가 2단 세로 쌓기 (IK+FSM)
├── main.py                     # [기초 데모] 큐브 2종 Top-down Pick & Place
├── models/                     # ROBOTIS OMX MJCF/STL 모델 및 젠가 씬 XML
├── src/omx_pnp/                # 비전, 역기구학, 궤적, FSM, RL 환경(OMXJengaEnv)
├── rl/                         # 4가지 방식 학습·평가·비교 스크립트
│   ├── train_bc.py             # ② 순수 모방학습 (BC) 학습
│   ├── train_sac.py            # ③ 순수 강화학습 (Pure SAC) 학습
│   ├── train_bc_sac.py         # ④ 하이브리드 (BC+SAC) 학습
│   ├── compare_four_methods.py # 4가지 방식 동일 랜덤 조건 정량 비교 (표/CSV/그래프/GIF)
│   ├── eval_bc.py              # 학습된 BC 모델 3D 뷰어 실행
│   └── eval_sac.py             # 학습된 SAC / BC+SAC 모델 3D 뷰어 실행
└── pretrained/place/           # 미리 학습 완료된 베스트 모델 3종 + 비교 그래프/CSV
```

---

## 1. 환경 설치 (최초 1회, Python 3.9 ~ 3.12 권장)

### macOS / Linux
```bash
cd omx_pick_and_place
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-rl.txt
```

### Windows (PowerShell)
```powershell
cd omx_pick_and_place
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements-rl.txt
```

> **주의 (macOS)**: MuJoCo 3D 뷰어를 띄우는 명령만 `python` 대신 **`mjpython`**을 사용합니다. (Windows/Linux는 모두 `python` 사용)

---

## 2. 메인 시뮬레이션 확인 (Eye-in-Hand 웹캠 + 젠가 2단 세로 쌓기)

실제 젠가 외형(**긴 측면 검정색 + 양 끝 단면 나무색**)을 손목 RGB 웹캠으로 인식해 2단(150 mm) 세로로 쌓습니다.

- **3D 뷰어 실행**:
  - macOS: `mjpython jenga_stack.py`
  - Windows / Linux: `python jenga_stack.py`
- **헤드리스 물리 검증 + GIF/카메라 인식 화면 저장**:
  ```bash
  python jenga_stack.py --headless --record outputs/jenga_stack.gif --save-frames outputs/jenga_frames
  ```
  - 우측 패널 → `Camera` → `wrist_cam` 선택 시 손목 웹캠 시점으로 볼 수 있습니다.

---

## 3. [빠른 테스트] 미리 학습된 모델로 4자 비교 바로 실행 (10초 완료)

`pretrained/place/` 폴더에 이미 학습된 모델 3종이 들어 있으므로, **재학습 없이 즉시** 4가지 방식을 같은 랜덤 젠가 위치 20회에서 비교할 수 있습니다.

### 3-1. 4자 정량 비교표 + 그래프 + GIF 생성
```bash
python rl/compare_four_methods.py \
  --task place \
  --bc-model pretrained/place/bc_model.pt \
  --sac-model pretrained/place/sac_pure_best_model.zip \
  --bcsac-model pretrained/place/bc_sac_best_model.zip \
  --episodes 20 \
  --record
```
- 출력 결과:
  - 터미널: 성공률(%), XY/Z 오차(mm), 기울기(°), 소요 시간(s) 비교표
  - `outputs/rl/comparison_4way_place.png` (4자 비교 막대그래프)
  - `outputs/rl/comparison_4way_place.csv` (엑셀/보고서용 CSV)
  - `outputs/rl/4way_*_place_ep0.gif` (동일 초기 위치에서의 4가지 방식 동작 GIF)

### 3-2. 각 학습 모델 3D 뷰어로 직접 보기
*(Windows/Linux는 `mjpython` 대신 `python` 사용)*
```bash
# ② Pure BC (순수 모방학습)
mjpython rl/eval_bc.py --task place --model pretrained/place/bc_model.pt

# ③ Pure SAC (순수 강화학습)
mjpython rl/eval_sac.py --task place --model pretrained/place/sac_pure_best_model.zip

# ④ BC + SAC (하이브리드 RL)
mjpython rl/eval_sac.py --task place --model pretrained/place/bc_sac_best_model.zip
```

### 3-3. 카메라 인식 오차(노이즈) 강인성 추가 실험
실제 웹캠 오차(예: `3 mm` 또는 `5 mm`)를 가정해 4가지 방식의 성능 저하를 비교할 수 있습니다:
```bash
python rl/compare_four_methods.py \
  --task place \
  --bc-model pretrained/place/bc_model.pt \
  --sac-model pretrained/place/sac_pure_best_model.zip \
  --bcsac-model pretrained/place/bc_sac_best_model.zip \
  --episodes 20 \
  --obs-noise-mm 5.0
```

---

## 4. [직접 재학습] 4가지 방식 처음부터 학습하기 (`place` 또는 `stack2`)

`--task`를 `place`(1단 배치) 또는 `stack2`(이미 서 있는 1단 위에 2단 세로 쌓기, 150 mm)로 바꿔 동일한 실험을 진행할 수 있습니다.

```bash
# ② Pure BC (순수 모방학습 — 보상 없음, 약 15초)
python rl/train_bc.py --task stack2 --demos 250 --epochs 200 --batch-size 256

# ③ Pure SAC (순수 강화학습 — 데모 0개, 120k 스텝 약 8분)
python rl/train_sac.py --task stack2 --timesteps 120000 --demo-episodes 0 --out-dir outputs/rl/sac_stack2_pure

# ④ BC + SAC (모방 사전초기화 + Critic Warmup + BC-Anchored SAC, 약 3~5분)
python rl/train_bc_sac.py --task stack2 --demos 200 --timesteps 40000

# 4자 비교 실행 (stack2 기준)
python rl/compare_four_methods.py \
  --task stack2 \
  --bc-model outputs/rl/bc_stack2/bc_model.pt \
  --sac-model outputs/rl/sac_stack2_pure/best_model.zip \
  --bcsac-model outputs/rl/bc_sac_stack2/best_model.zip \
  --episodes 20 \
  --record
```

---

## 5. 기존 실험 기준치 (`pretrained/place/`, 20회 평가 결과)

| 방식 | 학습 조건 / 소요 시간 | 성공률 (%) | XY 오차 (mm) | Z 오차 (mm) | 기울기 (°) | 소요 시간 (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **① IK + FSM (계산)** | 학습 없음 | **100.0%** | **0.92** | **0.03** | **0.00°** | **2.74s** |
| **② Pure BC (모방)** | 250 데모 지도학습 (14초) | **50.0%** | 7.84 | 0.06 | 0.58° | 2.86s |
| **③ Pure SAC (강화)** | 데모 0개 · 120k 스텝 (7분 50초) | **0.0%** | 46.70 | 0.99 | 12.36° | 6.00s |
| **④ BC + SAC (하이브리드)** | BC 초기화 + 35k SAC (2분 45초) | **15.0%** *(eval 30%)* | **4.73** | **0.03** | **0.00°** | **2.72s** |

---

## 6. 실제 ROBOTIS OMX + USB 웹캠 테스트 전환 체크리스트

1. **카메라 교체**: `MuJoCoWristCamera` → `src/omx_pnp/vision.py`의 `OpenCVWebcamCamera(device_index=0)`
2. **웹캠 캘리브레이션**: OpenCV 체커보드로 `CameraIntrinsics(fx, fy, cx, cy)` 측정 + `models/omx_pick_and_place.xml`의 `wrist_cam` `pos`/`xyaxes`를 실측값으로 수정
3. **로봇 인터페이스 연결**: `MuJoCoOMXInterface` → ROS 2 `open_manipulator` (`src/omx_pnp/ros2_bridge_template.py`) 또는 Dynamixel SDK 직접 연결
4. **무부하 안전 검증**: 토크 OFF 상태에서 5개 관절 + 그리퍼의 0도 기준 및 회전 방향(`+`/`-`) 일치 확인 → 속도 0.5배 빈손 경로 확인 후 젠가 실전 테스트

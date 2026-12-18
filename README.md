# ROBOTIS OMX Pick & Place & Vertical Jenga Stacking (MuJoCo)

ROBOTIS 공식 **OMX (5-DOF + Gripper)** MJCF 모델을 기반으로 한 MuJoCo 시뮬레이션 프로젝트입니다.  
실제 로봇이나 카메라를 연결하지 않고도 노트북 로컬에서 전체 비전·제어 파이프라인을 시뮬레이션하고 검증할 수 있으며, 추후 **ROS 2 + 실기 OMX + USB 웹캠(Sim-to-Real)**으로 바로 전환할 수 있도록 인터페이스를 분리했습니다.

## 핵심 기능: Eye-in-Hand RGB 웹캠 + 젠가 세로 쌓기 (`jenga_stack.py`)

1. **Eye-in-Hand 손목 카메라 (`wrist_cam`)**: `link5` 상단에 일반 RGB 웹캠(640×480, `fovy=60°`)을 장착했습니다.
2. **단안 RGB 3D 위치 추정 (`src/omx_pnp/vision.py`)**:
   - 시뮬레이션 ground truth를 사용하지 않고, `wrist_cam` RGB 영상에서 **나무 윗면 단면 + 검정 측면 인접 필터(`wood_top_black`)**(또는 `black_top_wood` / `color` / `aruco`)로 서 있는 젠가 블록(25×15×75 mm)을 검출합니다.
   - 로봇 순기구학(FK)으로 계산한 Hand-Eye 카메라 자세(`T_world_cam`)와 알려진 블록 상단 높이(`z = 75 mm`) 평면 교차(Ray-Plane Intersection)로 3D 좌표를 1 mm 미만 오차로 복원합니다.
3. **수평 측면 파지(Side-Grasp) & 2단 세로 스태킹 (`src/omx_pnp/jenga_fsm.py`)**:
   - Top-down 자세(`pitch=90°`)는 OMX의 Z 도달 한계(~128 mm) 때문에 세로 젠가 2단 탑(150 mm)을 쌓기 어렵습니다.
   - 수평 측면 파지(`pitch=0°`, 도달 높이 최대 ~280 mm)로 무게중심 부근(`z=40 mm`)을 파지한 뒤, 타워 위로 부드럽게 하강해 내려놓고 **방사 방향 뒤로 후퇴(Radial Retreat)**하여 탑이 쓰러지지 않게 2단(150 mm) 세로로 쌓습니다.

## 프로젝트 구조

```text
omx_pick_and_place/
├── jenga_stack.py                       # [메인] Eye-in-Hand RGB 카메라 + 젠가 2단 세로 쌓기
├── main.py                              # [기초 데모] 큐브 2종 Top-down Pick & Place
├── models/
│   ├── robotis_omx/                     # ROBOTIS-GIT/robotis_mujoco_menagerie 원본 OMX 모델 & STL
│   ├── omx_pick_and_place.xml           # ee_tcp, 손목 카메라(wrist_cam), 핑거 패드 충돌 보강 MJCF
│   ├── scene_jenga_stack.xml            # 서 있는 젠가 2개(25×15×75 mm, 검정 긴 측면+나무 단면) + 스태킹 존
│   ├── scene_jenga_rl.xml               # 강화학습/모방학습 비교용 씬
│   └── scene_pick_and_place.xml         # 기초 큐브 Pick & Place 씬
├── rl/                                  # 4자 비교 실험 (IK+FSM / Pure BC / Pure SAC / BC+SAC)
└── src/omx_pnp/
    ├── config.py                        # 조인트 이름/한계, 젠가 치수, 스캔/홈 자세
    ├── kinematics.py                    # 5-DOF FK/IK + 손목 카메라 Hand-Eye FK (`camera_pose`)
    ├── trajectory.py                    # 조인트/직교공간 Minimum-Jerk 궤적 생성 (ROS 2 변환 지원)
    ├── vision.py                        # CameraInterface, MuJoCoWristCamera, OpenCVWebcamCamera, RGB 검출기
    ├── robot_interface.py               # OMXRobotInterface 추상화 + MuJoCoOMXInterface
    ├── jenga_fsm.py                     # Eye-in-Hand 스캔 + 수평 측면 파지 세로 젠가 스태킹 FSM
    ├── fsm.py                           # 기초 큐브 Top-down Pick & Place FSM
    └── ros2_bridge_template.py          # 추후 ROS 2 rclpy 실기 연동용 어댑터 템플릿
```

## 팀원 환경 설치 및 실행 방법 (실제 로봇 연결 불필요)

### 1. 가상환경 생성 및 패키지 설치 (최초 1회)

**macOS / Linux:**
```bash
cd omx_pick_and_place
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
cd omx_pick_and_place
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. 젠가 세로 쌓기 — 인터랙티브 3D 뷰어 실행

- **macOS** (MuJoCo 뷰어는 반드시 `mjpython` 사용):
  ```bash
  mjpython jenga_stack.py
  ```
- **Windows / Linux**:
  ```bash
  python jenga_stack.py
  ```

### 3. 헤드리스 물리 검증 + GIF/스냅샷/손목카메라 결과 저장 (OS 공통)
```bash
python jenga_stack.py --headless --record outputs/jenga_stack.gif --save-frames outputs/jenga_frames
```

### 4. 기초 큐브 Pick & Place 데모
- **macOS**: `mjpython main.py`
- **Windows / Linux**: `python main.py`

## 추후 실제 로봇 + USB 웹캠 연결 전환 가이드

1. **카메라 교체**: `jenga_stack.py`에서 `MuJoCoWristCamera` 대신 `src/omx_pnp/vision.py`의 `OpenCVWebcamCamera(device_index=0)`로 교체하고, OpenCV 체커보드 캘리브레이션으로 얻은 `CameraIntrinsics`를 넣습니다.
2. **로봇 교체**: `MuJoCoOMXInterface` 대신 `src/omx_pnp/ros2_bridge_template.py`를 `open_manipulator` ROS 2 토픽(`/joint_states`, `/arm_controller/joint_trajectory`, `/gripper_controller/gripper_cmd`)에 연결합니다.
3. **젠가 마커**: 실제 젠가 상단에 시뮬레이션처럼 고대비 색테이프를 붙이거나, 12 mm ArUco 마커를 붙여 `vision_mode="aruco"`로 전환하면 조명 변화에도 강인하게 동작합니다.

---

## 강화학습 (SAC) 학습 및 IK+FSM 정량 비교 (`rl/`)

기존 고전 제어(`IK+FSM`)와 강화학습(`SAC`, Operational Space Control)을 **동일한 랜덤 젠가 배치 조건**에서 비교할 수 있습니다.

### 1. 강화학습 패키지 설치
```bash
pip install -r requirements-rl.txt
```

### 2. SAC 정책 학습 (Stage 1: 단일 젠가 세로 옮기기 → Stage 2: 2단 세로 쌓기)
```bash
# Stage 1: 랜덤 위치 젠가 1개 Pick & Place (순수 SAC)
python rl/train_sac.py --task place --timesteps 80000

# Stage 1 (빠른 수렴 — IK 데모 25개 리플레이 버퍼 시딩, RLPD 방식)
python rl/train_sac.py --task place --timesteps 40000 --demo-episodes 25

# Stage 2: 2단 세로 쌓기 (Stage 1 가중치 커리큘럼 전이)
python rl/train_sac.py --task stack2 --timesteps 60000 \
    --pretrained outputs/rl/sac_place/best_model.zip --demo-episodes 25
```

### 3. IK+FSM vs SAC 동일 조건 정량 비교 (표 + 그래프 + CSV + GIF)
```bash
python rl/compare_ik_vs_sac.py \
    --task place \
    --sac-model outputs/rl/sac_place/best_model.zip \
    --episodes 20 \
    --record
```

### 4. 학습된 SAC 정책을 3D 뷰어로 직접 보기
- **macOS**: `mjpython rl/eval_sac.py --task place --model outputs/rl/sac_place/best_model.zip`
- **Windows / Linux**: `python rl/eval_sac.py --task place --model outputs/rl/sac_place/best_model.zip`

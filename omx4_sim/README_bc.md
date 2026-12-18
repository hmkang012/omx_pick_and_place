# 모방학습 (BC + DAgger) — `stand_bc.py`
```
pip install mujoco numpy opencv-python scikit-learn
python stand_bc.py expert 40   # 규칙 기반 시연 (카메라 좌표 사용)
python stand_bc.py train       # 시연 80회 -> BC -> DAgger 6라운드, bc_model.pkl 저장 (CPU 2코어로 약 11분)
python stand_bc.py eval 40     # 저장된 정책 평가 (로봇을 놓고 B를 A 위에 쌓고 그리퍼를 연 것까지 성공)
```
- 정책 입력(18개): 측정된 툴 xyz, 명령-측정 차이, 그리퍼 열림/명령, 카메라로 본 A·B 위치(사진 1장, 툴 기준 상대값), 단계 플래그(집기 전/운반 중/놓음), 집을 때 기록한 3개 값.
- 정책 출력: 툴 이동량 xyz(3) + 그리퍼 닫기/열기. 닫기는 즉시, 열기는 일정 속도(`RAMP`)로.
- 모델: sklearn MLP 256x3 (Colab에서 그대로 실행 가능, torch 불필요).
- DAgger: 정책이 직접 굴린 상태를 규칙 기반 시연이 다시 라벨링해서 데이터에 추가합니다.

## 측정 결과 (시뮬, 카메라 좌표 사용, 도미노가 로봇 쪽을 향함, 간격 70 mm 이상, 방위 ±35°)
| | strict 성공 | B가 A 위에 섬 | 평균 스텝 |
|---|---|---|---|
| 규칙 기반 시연 (40회) | 40/40 | 40/40 | 78 |
| 학습된 정책 (40회, 데이터 약 3.1만 샘플) | 29/40 | 32/40 | 116 |

학습된 정책 40회 중 7회는 300스텝 안에 그리퍼를 열지 못하고 멈췄습니다.
- 성공 기준은 이전과 같고 "그리퍼를 연 상태"까지 포함입니다.
- DAgger 라운드마다 20회 평가가 4/20 ~ 16/20 사이에서 크게 흔들렸습니다. 정책 성능은 아직 불안정합니다. 라운드/데이터를 늘리면 더 오를 가능성이 있지만 확인하지 않았습니다.
- 위 값은 시뮬레이션입니다. 실물 로봇에서 정책을 돌려 보지는 않았습니다. 실물에서는 `export_trajectory.py` + `ros_replay.py` 경로(규칙 기반 계획)가 더 안전합니다.

# 학습된 정책으로 실물 OM-X 움직이기 — `ros_policy.py` (실물 미검증)
`bc_model.npz`(학습된 가중치)로, 0.2초마다 "관절값 읽기 → 정책 → 관절 목표 + 그리퍼 명령"을 반복하는 노드입니다.
시뮬 안의 가짜 로봇으로 같은 제어 코드를 돌려 본 결과: **12번 중 9번 성공** (`python3 ros_policy.py --sim 12`). 실물 로봇과 ROS 부분은 하드웨어로 확인하지 못했습니다.

컨테이너 안에서 (파이썬 패키지는 mujoco만 추가):
```
pip install --break-system-packages mujoco
```
호스트에서 파일 복사 (`<컨테이너이름>`은 `docker ps`로 확인):
```
cd ~/omx4_stand
docker cp ros_policy.py <컨테이너이름>:/root/
docker cp omx4_stand_env.py <컨테이너이름>:/root/
docker cp omx4_stand_expert.py <컨테이너이름>:/root/
docker cp bc_model.npz <컨테이너이름>:/root/
docker cp robotis_open_manipulator_x <컨테이너이름>:/root/
```
컨테이너 안에서 (드라이버가 떠 있는 상태, `cd /root`):
```
python3 ros_policy.py --check          # joint_states 이름과 값 확인 (그리퍼 이름이 gripper_left_joint 인지)
python3 ros_policy.py --b <Bx> <By> --a <Ax> <Ay> --dry-run     # 로봇 안 움직이고 첫 3틱 계산만
python3 ros_policy.py --b <Bx> <By> --a <Ax> <Ay> --run --slow 4 --max-joint-speed 0.4
```
- B = 로봇에서 먼 도미노(집을 것), A = 가까운 도미노(밑). 좌표는 `real_camera_example.py detect` 결과(로봇 베이스 기준, m).
- 팔이 접힌 시작 자세여도 됩니다. 시작하면 그리퍼를 열고, 툴이 아래를 향하는 학습 시작 자세로 천천히(약 8초) 이동한 뒤 정책을 돌립니다. 접힌 자세에서 시작하는 경우도 시뮬에서 12번 중 9번 성공이었습니다. 멈추려면 Ctrl+C, 위험하면 전원 스위치.
- 그리퍼 열린 값이 0.013 근처로 안 나오면(`gripper q after open`) 시뮬과 값 정의가 다른 것이니 멈추고 알려 주세요.

# 시뮬레이션 (MuJoCo, OpenMANIPULATOR-X: 4관절 + 그리퍼, 서 있는 도미노 2개 쌓기)

설치:  pip install mujoco numpy opencv-python scikit-learn      (venv 권장)
화면 없는 서버에서는 앞에 MUJOCO_GL=egl 을 붙임.

## 파일
- omx4_stand_env.py      환경(OM-X 4관절+그리퍼, 도미노 2개 A=밑, B=위, 카메라 front/top)
- omx4_stand_expert.py   규칙 기반 전문가 (좌표를 알 때 B를 집어 A 위에 쌓음)
- domino_vision.py       배경 차분 + 호모그래피로 도미노 위치 인식
- stand_bc.py            모방학습(BC + DAgger): expert N / train / eval N   -> bc_model.pkl
- export_numpy_policy.py bc_model.pkl -> bc_model.npz (numpy만으로 실행)
- ros_policy.py          --sim N : 학습된 정책을 가짜 로봇에서 N번 실행 (실로봇 코드와 같은 제어 루프)
- test_stack.py          전문가 테스트:  python test_stack.py radial 35 20
- run_vision_stack.py    카메라(시뮬)로 인식 -> 쌓기
- test_vision.py / test_world.py / test_camera_run.py   인식·보정 테스트
- export_trajectory.py   쌓기 궤적을 trajectory.json 으로 저장
- camera_run.py / arm_pose.py   실로봇(손목 카메라)용

## 실행 예
    python test_stack.py radial 35 20          # 전문가, 20회: 성공 개수 출력
    python run_vision_stack.py                 # 시뮬 카메라로 인식 후 쌓기
    python stand_bc.py eval 40                 # 학습된 정책 40회 평가 (bc_model.pkl 필요)
    python ros_policy.py --sim 12              # numpy 정책(bc_model.npz)을 가짜 로봇에서 12회
    python stand_bc.py expert 80 && python stand_bc.py train     # 처음부터 다시 학습

## 측정 결과 (시뮬레이션)
- 전문가, 좌표 알고 도미노가 로봇을 향할 때: 20/20 (엄격 기준: xy<4mm, z<3mm, 각도<10도, 기울기<8도)
- 시뮬 카메라로 인식 후 쌓기: 16/16, 인식 오차 평균 0.6 mm
- 학습된 정책(BC+DAgger): 엄격 29/40, A 위에 서 있음 32/40

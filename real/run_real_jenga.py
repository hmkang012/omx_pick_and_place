"""Real Hardware Controller for ROBOTIS OpenMANIPULATOR-X (4-DOF XM430, IDs 11-15) + Logitech C270.

Implements Way A: Detect 2 standing Jenga blocks via fixed overhead C270 webcam,
pick the right block (#2) horizontally, and stack it vertically onto the left block (#1).

SAFE PROGRESSIVE RUN ORDER (run from macOS Terminal):
  1) Read-only status check (ZERO motion):
     .venv/bin/python real/run_real_jenga.py --mode status

  2) Verify gripper open/close ticks (current-limited, safe):
     .venv/bin/python real/run_real_jenga.py --mode gripper-test

  3) Slow move to upright HOME pose:
     .venv/bin/python real/run_real_jenga.py --mode home

  4) Hover 5 cm ABOVE right Jenga (#2) to visually verify alignment BEFORE touching:
     .venv/bin/python real/run_real_jenga.py --mode hover-test --base-offset-x 3.5

  5) Execute Way A (pick #2 -> stack vertically on #1 -> 2-tier 150 mm tower):
     .venv/bin/python real/run_real_jenga.py --mode stack --base-offset-x 3.5
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Tuple
import cv2
import numpy as np
from dynamixel_sdk import PacketHandler, PortHandler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "real"))

from c270_vision import (
    DEFAULT_CALIB_PATH,
    BoardCalibration,
    capture_c270_frame,
    detect_held_jenga_xy_at_height,
    detect_jengas_on_30cm_board,
)
from omx4_kinematics import JOINT_LOWER, JOINT_UPPER, OpenManipulatorXKinematics

# XM430-W350 Protocol 2.0 Control Table Addresses
ADDR_DRIVE_MODE = 10
ADDR_TORQUE_ENABLE = 64
ADDR_HARDWARE_ERROR = 70
ADDR_GOAL_CURRENT = 102
ADDR_PROFILE_ACCELERATION = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_CURRENT = 126
ADDR_PRESENT_POSITION = 132

ARM_IDS = (11, 12, 13, 14)
GRIPPER_ID = 15

# Safe upright ready home pose & tucked-back scan pose (leaves 30x30 cm board 100% unobstructed for C270)
HOME_Q = np.array([0.0, -0.55, +0.35, +0.20], dtype=np.float64)
SCAN_Q = np.array([0.0, -1.25, +0.45, -0.50], dtype=np.float64)


def rad_to_ticks(rad: float) -> int:
    return int(np.clip(round(2048.0 + rad * (4096.0 / (2.0 * np.pi))), 0, 4095))


def ticks_to_rad(ticks: int) -> float:
    return float((ticks - 2048.0) * (2.0 * np.pi / 4096.0))


class RealOpenManipulatorX:
    """Direct USB Dynamixel SDK driver for ROBOTIS OpenMANIPULATOR-X (IDs 11-15).

    Automatically checks Drive Mode bit 2 (Time-based Profile vs Velocity-based Profile):
    On factory OpenMANIPULATOR-X, Drive Mode = 4/5 (Time-based Profile), where Profile Velocity
    is move duration in milliseconds (e.g. 2500 ms = smooth 2.5 s motion).
    """

    def __init__(
        self,
        port: str = "/dev/tty.usbserial-FT9BTK3S",
        baudrate: int = 1000000,
        move_time_ms: int = 2500,
        accel_time_ms: int = 800,
        gripper_time_ms: int = 1000,
        gripper_current: int = 200,
    ) -> None:
        self.port_name = port
        self.baudrate = baudrate
        self.move_time_ms = move_time_ms
        self.accel_time_ms = accel_time_ms
        self.gripper_time_ms = gripper_time_ms
        self.gripper_current = gripper_current
        self.time_based = True

        self.ph = PortHandler(port)
        self.pk = PacketHandler(2.0)
        if not self.ph.openPort():
            raise RuntimeError(f"Failed to open serial port {port}")
        if not self.ph.setBaudRate(baudrate):
            raise RuntimeError(f"Failed to set baudrate {baudrate}")

    def close(self) -> None:
        self.ph.closePort()

    def read_status(self) -> Tuple[np.ndarray, int]:
        q = np.zeros(4, dtype=np.float64)
        for i, dxl_id in enumerate(ARM_IDS):
            pos, res, _ = self.pk.read4ByteTxRx(self.ph, dxl_id, ADDR_PRESENT_POSITION)
            if res != 0:
                raise RuntimeError(f"Failed reading position from ID {dxl_id}")
            q[i] = ticks_to_rad(pos)
        g_pos, res, _ = self.pk.read4ByteTxRx(self.ph, GRIPPER_ID, ADDR_PRESENT_POSITION)
        if res != 0:
            raise RuntimeError(f"Failed reading position from Gripper ID {GRIPPER_ID}")
        return q, int(g_pos)

    def read_arm_currents(self) -> np.ndarray:
        """Read signed 16-bit Present Current (2.69 mA/unit) on arm servos IDs 11..14."""
        currs = np.zeros(4, dtype=np.float64)
        for i, dxl_id in enumerate(ARM_IDS):
            raw, res, _ = self.pk.read2ByteTxRx(self.ph, dxl_id, ADDR_PRESENT_CURRENT)
            if res == 0:
                currs[i] = float(raw - 65536 if raw >= 32768 else raw)
        return currs

    def _set_arm_profile(self, move_ms: int, acc_ms: int) -> None:
        if self.time_based:
            pv, pa = int(move_ms), int(min(acc_ms, move_ms // 2))
        else:
            pv, pa = 18, 6
        for dxl_id in ARM_IDS:
            self.pk.write4ByteTxRx(self.ph, dxl_id, ADDR_PROFILE_VELOCITY, pv)
            self.pk.write4ByteTxRx(self.ph, dxl_id, ADDR_PROFILE_ACCELERATION, pa)

    def check_health_and_configure(self) -> None:
        dm11, _, _ = self.pk.read1ByteTxRx(self.ph, ARM_IDS[0], ADDR_DRIVE_MODE)
        self.time_based = bool(dm11 & 4)
        for dxl_id in ARM_IDS + (GRIPPER_ID,):
            hw_err, res, _ = self.pk.read1ByteTxRx(self.ph, dxl_id, ADDR_HARDWARE_ERROR)
            if res != 0 or hw_err != 0:
                raise RuntimeError(f"Servo ID {dxl_id} health error: comm={res}, hw_err={hw_err}")
            self.pk.write1ByteTxRx(self.ph, dxl_id, ADDR_TORQUE_ENABLE, 1)

        self._set_arm_profile(self.move_time_ms, self.accel_time_ms)
        if self.time_based:
            self.pk.write4ByteTxRx(self.ph, GRIPPER_ID, ADDR_PROFILE_VELOCITY, self.gripper_time_ms)
            self.pk.write4ByteTxRx(self.ph, GRIPPER_ID, ADDR_PROFILE_ACCELERATION, self.gripper_time_ms // 3)
        else:
            self.pk.write4ByteTxRx(self.ph, GRIPPER_ID, ADDR_PROFILE_VELOCITY, 25)
            self.pk.write4ByteTxRx(self.ph, GRIPPER_ID, ADDR_PROFILE_ACCELERATION, 8)
        self.pk.write2ByteTxRx(self.ph, GRIPPER_ID, ADDR_GOAL_CURRENT, self.gripper_current)

    def set_arm_goal(self, q_rad: np.ndarray, move_time_ms: int = 0) -> None:
        dur_ms = move_time_ms if move_time_ms > 0 else self.move_time_ms
        self._set_arm_profile(dur_ms, min(self.accel_time_ms, dur_ms // 3))
        q_safe = np.clip(np.asarray(q_rad, dtype=np.float64), JOINT_LOWER, JOINT_UPPER)
        for dxl_id, angle in zip(ARM_IDS, q_safe):
            self.pk.write4ByteTxRx(self.ph, dxl_id, ADDR_GOAL_POSITION, rad_to_ticks(float(angle)))
        self._wait_arm_reached(q_safe, timeout_s=dur_ms / 1000.0 + 1.0)

    def _wait_arm_reached(self, q_goal: np.ndarray, timeout_s: float = 3.5, tol_rad: float = 0.03) -> None:
        t0 = time.perf_counter()
        while (time.perf_counter() - t0) < timeout_s:
            q_cur, _ = self.read_status()
            if float(np.max(np.abs(q_cur - q_goal))) < tol_rad:
                time.sleep(0.25)
                return
            time.sleep(0.05)

    def move_cartesian_linear(
        self,
        kin: OpenManipulatorXKinematics,
        p_start: np.ndarray,
        p_goal: np.ndarray,
        pitch: float,
        q_start: np.ndarray,
        duration_s: float = 2.4,
        steps: int = 40,
    ) -> np.ndarray:
        """Silky-smooth straight Cartesian line via 5th-order min-jerk + time-based micro-segments."""
        dt = duration_s / steps
        # Set short overlapping time-based profile (~2x dt) so firmware smoothly blends waypoints
        self._set_arm_profile(int(round(dt * 1800)), int(round(dt * 400)))
        q_prev = q_start.copy()
        for k in range(1, steps + 1):
            t_step = time.perf_counter()
            u = k / steps
            s = 10 * u**3 - 15 * u**4 + 6 * u**5
            p_u = (1.0 - s) * p_start + s * p_goal
            ik = kin.solve_ik(p_u, pitch=pitch, q_init=q_prev)
            if not ik.success:
                raise RuntimeError(f"IK failed at {p_u.round(4)} (err={ik.pos_error:.4f})")
            q_prev = ik.q
            for dxl_id, angle in zip(ARM_IDS, q_prev):
                self.pk.write4ByteTxRx(self.ph, dxl_id, ADDR_GOAL_POSITION, rad_to_ticks(float(angle)))
            rem = dt - (time.perf_counter() - t_step)
            if rem > 0:
                time.sleep(rem)
        self._set_arm_profile(self.move_time_ms, self.accel_time_ms)
        self._wait_arm_reached(q_prev, timeout_s=1.2)
        return q_prev

    def descend_until_contact(
        self,
        kin: OpenManipulatorXKinematics,
        p_start: np.ndarray,
        z_expected: float,
        z_floor: float,
        pitch: float,
        q_start: np.ndarray,
        step_m: float = 0.001,
        step_dt: float = 0.075,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Dynamic force/encoder-sensing vertical descent for ANY Jenga distance & reach!

        1) Learns free-air baseline holding current on IDs 12..14 during the top 15 mm of descent.
        2) Inside the contact zone (z <= z_expected + 15 mm), monitors Jacobian-weighted upward
           unloading current (dI_up) + encoder Z following lag (z_meas - z_cmd).
        3) Stops IMMEDIATELY on gentle touch-down onto Block #1 (zero drop, zero crushing!),
           or stops safely at dynamic encoder-compensated z_floor.
        """
        total_dz = max(0.002, float(p_start[2] - z_floor))
        n_steps = max(2, int(round(total_dz / step_m)))
        self._set_arm_profile(int(round(step_dt * 1800)), int(round(step_dt * 450)))

        # Compute vertical Jacobian J_z at start posture (J_z[1..3] < 0 -> upward force gives +dI)
        eps = 1e-4
        z0_fk = kin.forward_kinematics(q_start)[0][2]
        jz = np.zeros(4, dtype=np.float64)
        for j in range(1, 4):
            qp = q_start.copy()
            qp[j] += eps
            jz[j] = (kin.forward_kinematics(qp)[0][2] - z0_fk) / eps
        w_up = np.maximum(0.0, -jz)
        w_sum = float(np.sum(w_up))
        w_up = w_up / w_sum if w_sum > 1e-6 else np.array([0.0, 0.33, 0.34, 0.33])

        q_prev = q_start.copy()
        p_curr = p_start.copy()
        baseline_samples = []
        i_base = None
        consec_hits = 0

        for k in range(1, n_steps + 1):
            t0 = time.perf_counter()
            z_cmd = float(p_start[2] - k * step_m)
            if z_cmd < z_floor:
                z_cmd = z_floor
            p_try = np.array([p_start[0], p_start[1], z_cmd], dtype=np.float64)
            ik = kin.solve_ik(p_try, pitch=pitch, q_init=q_prev)
            if not ik.success:
                print(f"  [Touch-Down] IK limit reached at z={z_cmd*100:.2f} cm — stopping cleanly.")
                break
            q_prev = ik.q
            p_curr = p_try
            for dxl_id, angle in zip(ARM_IDS, q_prev):
                self.pk.write4ByteTxRx(self.ph, dxl_id, ADDR_GOAL_POSITION, rad_to_ticks(float(angle)))

            rem = step_dt - (time.perf_counter() - t0)
            if rem > 0.01:
                time.sleep(rem)

            currs = self.read_arm_currents()
            q_meas, _ = self.read_status()
            z_meas = float(kin.forward_kinematics(q_meas)[0][2])
            z_lag_mm = (z_meas - z_cmd) * 1000.0  # > 0 means physical arm is held UP above z_cmd

            # Top free-air zone (above expected contact + 15 mm): learn posture-specific baseline current
            if z_cmd > (z_expected + 0.015):
                baseline_samples.append(currs)
                continue

            if i_base is None:
                i_base = np.median(baseline_samples, axis=0) if baseline_samples else currs.copy()
                print(f"  [Touch-Down] Free-air baseline current (IDs 12..14) = {i_base[1:].round(1)}")

            di = currs - i_base
            di_up = float(np.dot(w_up, di))       # Jacobian-weighted upward unloading (units)
            di_sum = float(np.sum(di[1:]))        # Total upward unloading across shoulder/elbow/wrist
            hit = (di_up >= 10.0 and z_lag_mm >= 0.7) or (di_up >= 16.0) or (di_sum >= 32.0)
            if hit:
                consec_hits += 1
            else:
                consec_hits = 0

            if consec_hits >= 2:
                print(
                    f"  [Touch-Down] 접촉 감지! z_cmd={z_cmd*100:.2f} cm, z_meas={z_meas*100:.2f} cm "
                    f"(dI_up={di_up:+.1f}, dI_sum={di_sum:+.1f}, z_lag={z_lag_mm:+.1f} mm) — 즉시 정지 후 놓기!"
                )
                break
        else:
            print(f"  [Touch-Down] 동적 하한 도달 z={p_curr[2]*100:.2f} cm (예상={z_expected*100:.2f} cm) — 안전 정지 후 놓기!")

        self._set_arm_profile(self.move_time_ms, self.accel_time_ms)
        time.sleep(0.2)
        return q_prev, p_curr

    def set_gripper_ticks(self, ticks: int, wait_s: float = 1.2) -> None:
        ticks = int(np.clip(ticks, 1100, 3000))
        self.pk.write4ByteTxRx(self.ph, GRIPPER_ID, ADDR_GOAL_POSITION, ticks)
        time.sleep(wait_s)


def confirm(prompt: str, auto_yes: bool) -> None:
    if auto_yes:
        return
    ans = input(f"\n[SAFETY CHECK] {prompt} (Enter = 진행 / q = 중단): ").strip().lower()
    if ans == "q":
        print("사용자가 중단했습니다.")
        raise SystemExit(0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real OpenMANIPULATOR-X + C270 Vertical Jenga Stacking (Way A)")
    parser.add_argument(
        "--mode",
        type=str,
        default="status",
        choices=["status", "gripper-test", "home", "hover-test", "stack"],
    )
    parser.add_argument("--port", type=str, default="/dev/tty.usbserial-FT9BTK3S")
    parser.add_argument("--camera", type=int, default=0, help="Logitech C270 camera index (verified: 0)")
    parser.add_argument("--image", type=str, default="", help="Optional saved image path instead of live C270 capture")
    parser.add_argument("--cam-height-cm", type=float, default=64.0)
    parser.add_argument("--base-offset-x", type=float, default=-1.2, help="Calibrated offset (cm): robot_X = board_X + base_offset_x")
    parser.add_argument("--base-offset-y", type=float, default=1.5, help="Calibrated offset (cm): robot_Y = board_Y + base_offset_y")
    parser.add_argument("--grasp-z-cm", type=float, default=5.0, help="Grasp height (cm) above board surface")
    parser.add_argument("--place-dz-cm", type=float, default=7.5, help="Nominal Jenga height (cm); actual release height is dynamically measured via encoders + touch-down current sensing")
    parser.add_argument("--board-z-cm", type=float, default=0.5, help="Thickness/elevation (cm) of white board above robot link1 base")
    parser.add_argument("--pitch-deg", type=float, default=-1.0, help="Approach pitch deg (-1 = auto-select optimal pitch for close or far Jenga reach!)")
    parser.add_argument("--gripper-open", type=int, default=2650, help="XM430 ID 15 ticks for OPEN gripper (ID 15 drive_mode=5 Reverse)")
    parser.add_argument("--gripper-close", type=int, default=1450, help="XM430 ID 15 ticks for CLOSED gripper (current-limited)")
    parser.add_argument("--move-ms", type=int, default=2500, help="Point-to-point move time in ms (2500 ms = gentle & smooth)")
    parser.add_argument("--yes", action="store_true", help="Skip interactive Enter confirmations")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    kin = OpenManipulatorXKinematics()
    robot = RealOpenManipulatorX(port=args.port, move_time_ms=args.move_ms)

    try:
        q_cur, g_cur = robot.read_status()
        tcp_cur, pitch_cur = kin.forward_kinematics(q_cur)
        print(f"Connected to {args.port}")
        print(f"  Current Arm Joints (deg): {np.rad2deg(q_cur).round(1)}")
        print(f"  Current TCP (cm): {(tcp_cur * 100).round(2)}, pitch={np.rad2deg(pitch_cur):.1f} deg")
        print(f"  Current Gripper ID 15 ticks: {g_cur} ({np.rad2deg(ticks_to_rad(g_cur)):+.1f} deg)")

        if args.mode == "status":
            return

        robot.check_health_and_configure()

        if args.mode == "gripper-test":
            confirm(f"그리퍼(ID 15)를 {args.gripper_open} -> {args.gripper_close} -> {args.gripper_open} 으로 천천히 여닫아 확인합니다.", args.yes)
            print(f"Moving Gripper -> {args.gripper_open} (OPEN)...")
            robot.set_gripper_ticks(args.gripper_open, wait_s=1.2)
            _, g1 = robot.read_status()
            print(f"  Present ticks = {g1}")
            print(f"Moving Gripper -> {args.gripper_close} (CLOSE)...")
            robot.set_gripper_ticks(args.gripper_close, wait_s=1.2)
            _, g2 = robot.read_status()
            print(f"  Present ticks = {g2}")
            print(f"Moving Gripper -> {args.gripper_open} (OPEN)...")
            robot.set_gripper_ticks(args.gripper_open, wait_s=1.2)
            print("그리퍼 방향이 반대라면 --gripper-open / --gripper-close 값을 서로 바꿔서 실행하세요!")
            return

        if args.mode == "home":
            confirm("로봇팔을 안전한 기본 HOME 자세로 천천히(2.5초) 이동합니다.", args.yes)
            robot.set_arm_goal(HOME_Q)
            robot.set_gripper_ticks(args.gripper_open, wait_s=1.2)
            print("HOME 도착 완료.")
            return

        # --- Vision Detection (hover-test & stack) ---
        if args.image:
            bgr = cv2.imread(args.image)
            if bgr is None:
                raise RuntimeError(f"Cannot read image: {args.image}")
        else:
            # Tuck arm back first so the 30x30 cm white board is 100% clear for C270
            confirm("카메라 촬영을 위해 로봇팔을 뒤로 천천히(2.5초) 접고 C270으로 보드를 촬영합니다.", args.yes)
            robot.set_arm_goal(SCAN_Q)
            time.sleep(0.3)
            bgr = capture_c270_frame(camera_index=args.camera)

        debug_img = PROJECT_ROOT / "outputs" / "real_cam" / "live_detected.png"
        blocks, _ = detect_jengas_on_30cm_board(
            bgr=bgr,
            cam_height_cm=args.cam_height_cm,
            base_offset_x_cm=args.base_offset_x,
            base_offset_y_cm=args.base_offset_y,
            save_debug_path=debug_img,
        )
        print(f"\n[C270 Vision] Detected {len(blocks)} standing Jenga block(s) (saved {debug_img}):")
        for b in blocks:
            print(
                f"  Block #{b.index}: board=({b.board_xy_cm[0]:.2f}, {b.board_xy_cm[1]:+.2f}) cm "
                f"-> robot=({b.robot_xy_m[0]*100:.2f}, {b.robot_xy_m[1]*100:+.2f}) cm"
            )
        if len(blocks) < 2:
            raise RuntimeError("Need 2 standing Jenga blocks (#1 left base, #2 right pick) on the white board!")

        base_blk = blocks[0]  # #1 Left Jenga (target base)
        pick_blk = blocks[1]  # #2 Right Jenga (to be picked & stacked on #1)

        z_grasp = (args.board_z_cm + args.grasp_z_cm) / 100.0
        z_place = z_grasp + (args.place_dz_cm / 100.0)
        z_lift = z_place + 0.035   # 35 mm clearance above 1st-tier top

        pick_xy = np.array(pick_blk.robot_xy_m, dtype=np.float64)
        base_xy = np.array(base_blk.robot_xy_m, dtype=np.float64)

        def radial_unit(xy: np.ndarray) -> np.ndarray:
            v = xy - np.array([0.012, 0.0])  # Joint1 pivot at x=+1.2 cm
            return v / max(1e-6, float(np.linalg.norm(v)))

        u_pick = radial_unit(pick_xy)
        u_base = radial_unit(base_xy)

        # Dynamic Optimal Pitch Selection + Full IK Pre-Check BEFORE moving the real robot!
        # Close Jengas (r=16..24 cm) use pitch=30 deg; far Jengas (r=25..35 cm) smoothly adapt to 25..0 deg!
        candidate_pitches = [args.pitch_deg] if args.pitch_deg >= 0.0 else [30.0, 25.0, 20.0, 15.0, 10.0, 5.0, 0.0]
        chosen_pitch = None
        chosen_wps = None
        chosen_results = None

        for p_deg in candidate_pitches:
            p_rad = float(np.deg2rad(p_deg))
            wps = [
                ("hover_pick", np.array([pick_xy[0], pick_xy[1], z_grasp + 0.075])),
                ("grasp", np.array([pick_xy[0], pick_xy[1], z_grasp])),
                ("lift", np.array([pick_xy[0], pick_xy[1], z_lift])),
                ("above_base", np.array([base_xy[0], base_xy[1], z_lift])),
                ("place", np.array([base_xy[0], base_xy[1], z_place])),
                (
                    "retreat",
                    np.array(
                        [
                            base_xy[0] - 0.055 * np.cos(p_rad) * u_base[0],
                            base_xy[1] - 0.055 * np.cos(p_rad) * u_base[1],
                            z_place + 0.055 * np.sin(p_rad),
                        ]
                    ),
                ),
            ]
            q_seed = HOME_Q.copy()
            ok_all = True
            sols = []
            for name, pt in wps:
                res = kin.solve_ik(pt, pitch=p_rad, q_init=q_seed)
                sols.append((name, pt, res))
                if not res.success:
                    ok_all = False
                    break
                q_seed = res.q
            if ok_all:
                chosen_pitch = p_rad
                chosen_wps = dict(wps)
                chosen_results = sols
                break

        if chosen_pitch is None or chosen_wps is None or chosen_results is None:
            raise RuntimeError(
                f"IK unreachable across all pitch angles {candidate_pitches} for "
                f"pick={pick_xy.round(3)*100} cm / base={base_xy.round(3)*100} cm!"
            )

        pitch = chosen_pitch
        p_hover_pick = chosen_wps["hover_pick"]
        p_grasp = chosen_wps["grasp"]
        p_lift = chosen_wps["lift"]
        p_above_base = chosen_wps["above_base"]
        p_place = chosen_wps["place"]
        p_retreat = chosen_wps["retreat"]

        r_pick = float(np.linalg.norm(pick_xy - np.array([0.012, 0.0])))
        r_base = float(np.linalg.norm(base_xy - np.array([0.012, 0.0])))
        print(
            f"\n[Dynamic IK Pre-Check] Auto-selected pitch = {np.rad2deg(pitch):.1f} deg "
            f"(r_pick={r_pick*100:.1f} cm, r_base={r_base*100:.1f} cm)"
        )
        for name, pt, res in chosen_results:
            print(f"  {name:11s}: pos={(pt*100).round(2)} cm -> q={np.rad2deg(res.q).round(1)} deg (err={res.pos_error*1000:.2f} mm)")

        if args.mode == "hover-test":
            confirm("로봇을 HOME → 오른쪽 젠가(#2) 위 7.5 cm 허공으로 천천히(2.5초) 이동해 정렬을 확인합니다.", args.yes)
            robot.set_arm_goal(HOME_Q)
            robot.set_gripper_ticks(args.gripper_open, wait_s=1.0)
            ik_h = kin.solve_ik(p_hover_pick, pitch=pitch, q_init=HOME_Q)
            robot.set_arm_goal(ik_h.q)
            if not args.image:
                after_bgr = capture_c270_frame(camera_index=args.camera)
                after_path = PROJECT_ROOT / "outputs" / "real_cam" / "hover_after.png"
                cv2.imwrite(str(after_path), after_bgr)
                print(f"[OK] Hover-after photo saved to {after_path}")
            print("\n오른쪽 젠가(#2) 바로 위 7.5 cm에 정지했습니다! 중심이 맞는지 눈으로 확인하세요.")
            print("오차가 보이면 --base-offset-x / --base-offset-y 값을 조정해 다시 확인하세요.")
            return

        # --- Full Way A Stacking Execution ---
        confirm("방식 A 실행: 오른쪽 젠가(#2)를 집어 왼쪽 젠가(#1) 위에 2단 세로로 천천히 쌓습니다.", args.yes)

        print("1) HOME 자세 & 그리퍼 열기")
        robot.set_arm_goal(HOME_Q)
        robot.set_gripper_ticks(args.gripper_open, wait_s=1.0)

        print("2) #2 바로 위(hover_pick) 이동 → 그리퍼 열린 채 천천히 수직 하강(grasp)")
        ik_hp = kin.solve_ik(p_hover_pick, pitch=pitch, q_init=HOME_Q)
        robot.set_arm_goal(ik_hp.q)
        q_now = robot.move_cartesian_linear(kin, p_hover_pick, p_grasp, pitch, ik_hp.q, duration_s=2.4)

        print("3) #2 그리퍼 파지(close) + 실제 엔코더 파지 높이(z_grasp_meas) 측정")
        robot.set_gripper_ticks(args.gripper_close, wait_s=1.2)
        q_grasp_meas, _ = robot.read_status()
        z_grasp_meas = float(kin.forward_kinematics(q_grasp_meas)[0][2])
        print(f"  [Dynamic Z] z_grasp_cmd={p_grasp[2]*100:.2f} cm -> z_grasp_actual={z_grasp_meas*100:.2f} cm (sag={(p_grasp[2]-z_grasp_meas)*1000:+.1f} mm)")

        print("4) #2 천천히 수직 들어올리기(lift)")
        q_now = robot.move_cartesian_linear(kin, p_grasp, p_lift, pitch, q_now, duration_s=2.4)

        print("5) #1 바로 위 고고도로 천천히 이동(above_base) + 실시간 비주얼 서보 정밀 정렬")
        ik_ab = kin.solve_ik(p_above_base, pitch=pitch, q_init=q_now)
        robot.set_arm_goal(ik_ab.q)
        q_ab = ik_ab.q.copy()
        p_above_corr = p_above_base.copy()

        # Measure real arm gravity sag at THIS exact placement reach (r_base)!
        q_ab_meas, _ = robot.read_status()
        z_ab_meas = float(kin.forward_kinematics(q_ab_meas)[0][2])
        z_sag_place = float(np.clip(p_above_corr[2] - z_ab_meas, -0.005, 0.015))
        z_held_top_cm = (z_ab_meas - z_grasp_meas) * 100.0 + 7.5
        print(
            f"  [Dynamic Z] above_base z_actual={z_ab_meas*100:.2f} cm (sag={z_sag_place*1000:+.1f} mm) "
            f"-> 들린 젠가 윗면 실측 높이={z_held_top_cm:.2f} cm"
        )

        if not args.image and DEFAULT_CALIB_PATH.exists():
            calib_vs = BoardCalibration.load(DEFAULT_CALIB_PATH)
            for vs_iter in range(1, 3):
                time.sleep(0.25)
                ab_bgr = capture_c270_frame(camera_index=args.camera)
                if vs_iter == 1:
                    cv2.imwrite(
                        str(PROJECT_ROOT / "outputs" / "real_cam" / "above_base.png"),
                        cv2.rotate(ab_bgr, cv2.ROTATE_180),
                    )
                held_xy = detect_held_jenga_xy_at_height(
                    ab_bgr,
                    calib_vs,
                    base_board_xy_cm=base_blk.board_xy_cm,
                    z_held_top_cm=z_held_top_cm,
                    save_debug_path=PROJECT_ROOT / "outputs" / "real_cam" / f"above_base_vs_{vs_iter}.png",
                )
                if held_xy is None:
                    print(f"  [Visual Servo #{vs_iter}] 들린 젠가 윗면 미검출 — 기존 좌표로 진행합니다.")
                    break
                err_x_cm = held_xy[0] - base_blk.board_xy_cm[0]
                err_y_cm = held_xy[1] - base_blk.board_xy_cm[1]
                err_mm = float(np.hypot(err_x_cm, err_y_cm) * 10.0)
                print(
                    f"  [Visual Servo #{vs_iter}] Held=({held_xy[0]:.2f}, {held_xy[1]:+.2f}) vs "
                    f"Base=({base_blk.board_xy_cm[0]:.2f}, {base_blk.board_xy_cm[1]:+.2f}) -> "
                    f"오차 dX={err_x_cm*10:+.1f} mm, dY={err_y_cm*10:+.1f} mm (총 {err_mm:.1f} mm)"
                )
                if err_mm <= 2.0:
                    print("  [Visual Servo] 정중앙 2 mm 이내 정렬 완료!")
                    break
                dx_m = float(np.clip(-err_x_cm / 100.0, -0.025, 0.025))
                dy_m = float(np.clip(-err_y_cm / 100.0, -0.025, 0.025))
                p_next = p_above_corr + np.array([dx_m, dy_m, 0.0])
                ik_corr = kin.solve_ik(p_next, pitch=pitch, q_init=q_ab)
                if not ik_corr.success:
                    print(f"  [Visual Servo #{vs_iter}] 보정 지점 IK 범위 밖 — 현재 위치 유지")
                    break
                print(f"  [Visual Servo #{vs_iter}] 중심 미세 보정 이동: dX={dx_m*1000:+.1f} mm, dY={dy_m*1000:+.1f} mm")
                q_ab = robot.move_cartesian_linear(kin, p_above_corr, p_next, pitch, q_ab, duration_s=1.2, steps=24)
                p_above_corr = p_next
                # Re-measure real z_ab_meas after lateral shift
                q_ab_meas, _ = robot.read_status()
                z_ab_meas = float(kin.forward_kinematics(q_ab_meas)[0][2])
                z_sag_place = float(np.clip(p_above_corr[2] - z_ab_meas, -0.005, 0.015))
                z_held_top_cm = (z_ab_meas - z_grasp_meas) * 100.0 + 7.5

        # Dynamic expected touch-down height (compensated for actual grasp height + reach-dependent gravity sag!)
        z_place_expected = z_grasp_meas + (args.place_dz_cm / 100.0) + z_sag_place
        z_place_floor = z_place_expected - 0.005  # allow searching up to 5 mm below expected contact

        print(
            f"6) #1 정중앙 위로 동적 접촉 감지 수직 하강 "
            f"(예상 접촉 z={z_place_expected*100:.2f} cm, 안전 하한={z_place_floor*100:.2f} cm) & 그리퍼 열기"
        )
        q_now, p_contact = robot.descend_until_contact(
            kin=kin,
            p_start=p_above_corr,
            z_expected=z_place_expected,
            z_floor=z_place_floor,
            pitch=pitch,
            q_start=q_ab,
        )
        robot.set_gripper_ticks(args.gripper_open, wait_s=1.3)

        p_retreat_dyn = np.array(
            [
                p_contact[0] - 0.055 * np.cos(pitch) * u_base[0],
                p_contact[1] - 0.055 * np.cos(pitch) * u_base[1],
                p_contact[2] + 0.055 * np.sin(pitch),
            ]
        )
        print("7) 접촉 위치에서 뒤쪽 천천히 후퇴(retreat) → HOME 복귀")
        q_now = robot.move_cartesian_linear(kin, p_contact, p_retreat_dyn, pitch, q_now, duration_s=2.2)
        robot.set_arm_goal(HOME_Q)
        if not args.image:
            time.sleep(0.3)
            after_bgr = capture_c270_frame(camera_index=args.camera)
            after_path = PROJECT_ROOT / "outputs" / "real_cam" / "stack_after.png"
            cv2.imwrite(str(after_path), cv2.rotate(after_bgr, cv2.ROTATE_180))
            print(f"[OK] Stack-after photo saved to {after_path}")
        print("\n=== 방식 A (2단 세로 젠가 쌓기) 완료! ===")

    except KeyboardInterrupt:
        print("\n[EMERGENCY STOP] Ctrl+C 감지 — 현재 위치에서 정지합니다.")
    finally:
        robot.close()


if __name__ == "__main__":
    main()

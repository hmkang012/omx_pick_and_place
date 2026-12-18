"""Real Hardware Imitation Learning (BC + DAgger) Runner for 4-DOF OpenMANIPULATOR-X + Logitech C270.

Runs the learned pure-NumPy BC+DAgger neural network (`real/models/bc_model_75mm.npz`,
exact same 18-obs / 4-act / 256x3 MLP format as teammate's `bc_model.npz` & `ros_policy.py`)
directly over USB Dynamixel SDK (NO ROS 2 / Docker needed!) for real 75 mm vertical Jenga stacking.

Usage:
  1) Dry-run check (ZERO robot motion — tests policy output on detected blocks):
     .venv/bin/python real/run_real_bc.py --dry-run

  2) Run learned BC+DAgger policy on real OpenMANIPULATOR-X:
     .venv/bin/python real/run_real_bc.py --run

  3) Pure raw neural-network rollout (disables visual-servo ctx.off refinement & current touch-down guard):
     .venv/bin/python real/run_real_bc.py --run --no-assist
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Optional

import cv2
import numpy as np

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
from run_real_jenga import (
    ADDR_GOAL_POSITION,
    ARM_IDS,
    HOME_Q,
    SCAN_Q,
    RealOpenManipulatorX,
    confirm,
    rad_to_ticks,
)
from train_bc_75mm import (
    DEFAULT_PITCH_RAD,
    GRASP_Z,
    JENGA_H,
    MAX_DELTA,
    MODEL_OUT_PATH,
    TRAVEL_Z,
    WS_HIGH,
    WS_LOW,
    BCCtx,
    NumpyBCPolicy,
    build_obs_18,
    radial_unit,
)


def ticks_to_grip_norm(ticks: int, g_open: int, g_close: int) -> float:
    return float(np.clip((ticks - g_close) / max(1.0, float(g_open - g_close)), 0.0, 1.0))


def grip_norm_to_ticks(g_norm: float, g_open: int, g_close: int) -> int:
    return int(round(g_close + float(np.clip(g_norm, 0.0, 1.0)) * (g_open - g_close)))


def choose_pitch_for_ab(
    kin: OpenManipulatorXKinematics,
    A: np.ndarray,
    B: np.ndarray,
    pitch_deg_arg: float,
) -> float:
    cands = [pitch_deg_arg] if pitch_deg_arg >= 0.0 else [30.0, 25.0, 20.0, 15.0, 10.0, 5.0, 0.0]
    u_a = radial_unit(A)
    for p_deg in cands:
        p = float(np.deg2rad(p_deg))
        pts = [
            np.array([B[0], B[1], TRAVEL_Z]),
            np.array([B[0], B[1], GRASP_Z]),
            np.array([A[0], A[1], TRAVEL_Z]),
            np.array([A[0], A[1], GRASP_Z + JENGA_H]),
            np.array([A[0] - 0.055 * np.cos(p) * u_a[0], A[1] - 0.055 * np.cos(p) * u_a[1], GRASP_Z + JENGA_H + 0.055 * np.sin(p)]),
        ]
        q_seed = HOME_Q.copy()
        ok = True
        for pt in pts:
            res = kin.solve_ik(pt, pitch=p, q_init=q_seed)
            if not res.success:
                ok = False
                break
            q_seed = res.q
        if ok:
            return p
    return DEFAULT_PITCH_RAD


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Real OpenMANIPULATOR-X Imitation Learning (BC+DAgger) Runner")
    ap.add_argument("--npz", type=str, default=str(MODEL_OUT_PATH), help="Path to pure-NumPy BC policy .npz")
    ap.add_argument("--port", type=str, default="/dev/tty.usbserial-FT9BTK3S")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--image", type=str, default="", help="Optional saved image path instead of live C270")
    ap.add_argument("--base-offset-x", type=float, default=-1.2)
    ap.add_argument("--base-offset-y", type=float, default=1.5)
    ap.add_argument("--pitch-deg", type=float, default=-1.0, help="-1 = auto-select optimal pitch")
    ap.add_argument("--gripper-open", type=int, default=2650)
    ap.add_argument("--gripper-close", type=int, default=1450)
    ap.add_argument("--dt", type=float, default=0.22, help="Control tick period in seconds (0.22s ~ 4.5 Hz smooth)")
    ap.add_argument("--max-joint-speed", type=float, default=0.55, help="Max joint speed limit [rad/s] for hardware safety")
    ap.add_argument("--max-ticks", type=int, default=240, help="Max policy control ticks")
    ap.add_argument("--dry-run", action="store_true", help="ZERO robot motion: test policy rollout on detected/sample coordinates")
    ap.add_argument("--run", action="store_true", help="Execute learned BC policy on real OpenMANIPULATOR-X")
    ap.add_argument("--no-assist", action="store_true", help="Pure raw BC rollout without visual-servo off refinement or current touch-down guard")
    ap.add_argument("--yes", action="store_true", help="Skip interactive Enter confirmations")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.dry_run or args.run):
        print("실행 모드를 지정하세요: --dry-run (무동작 테스트) 또는 --run (실물 로봇 실행)")
        return

    policy = NumpyBCPolicy(args.npz)
    kin = OpenManipulatorXKinematics()
    print(f"[BC Policy Loaded] {args.npz} ({policy.n} layers, obs_dim={len(policy.mu)}, act_dim={len(policy.ymu)})")

    if args.dry_run:
        # Pure offline dry-run check (zero hardware movement!)
        if args.image:
            bgr = cv2.imread(args.image)
            blocks, _ = detect_jengas_on_30cm_board(
                bgr,
                base_offset_x_cm=args.base_offset_x,
                base_offset_y_cm=args.base_offset_y,
            )
            A = np.array(blocks[0].robot_xy_m)
            B = np.array(blocks[1].robot_xy_m)
        else:
            A = np.array([0.18, +0.055])
            B = np.array([0.18, -0.055])
        pitch = choose_pitch_for_ab(kin, A, B, args.pitch_deg)
        bc_start_xyz = np.array([0.185, 0.0, 0.170], dtype=np.float64)
        ik_start = kin.solve_ik(bc_start_xyz, pitch=pitch, q_init=HOME_Q)
        q_cur = ik_start.q.copy() if ik_start.success else HOME_Q.copy()
        ctx = BCCtx(A=A, B=B)
        ee_cur, _ = kin.forward_kinematics(q_cur)
        ee_target = ee_cur.copy()
        g_meas = 1.0
        g_cmd = 1.0
        print(f"[DRY-RUN] A={A.round(3)} m, B={B.round(3)} m, auto-pitch={np.rad2deg(pitch):.1f} deg, start_ee={(ee_cur*100).round(2)} cm")
        for k in range(160):
            obs = build_obs_18(ee_cur, ee_target, g_meas, g_cmd, ctx)
            a, g = policy(obs)
            g_cmd = float(g)
            ee_target = np.clip(ee_target + a * MAX_DELTA, WS_LOW, WS_HIGH)
            ee_target = ee_cur + np.clip(ee_target - ee_cur, -0.025, 0.025)
            ik = kin.solve_ik(ee_target, pitch=pitch, q_init=q_cur)
            if ik.success:
                dq = np.clip(ik.q - q_cur, -args.max_joint_speed * args.dt, args.max_joint_speed * args.dt)
                q_cur = np.clip(q_cur + dq, JOINT_LOWER, JOINT_UPPER)
            ee_cur, _ = kin.forward_kinematics(q_cur)
            g_phys = 0.40 if (g_cmd < 0.5 and ctx.stage <= 1) else g_cmd
            g_meas = float(np.clip(g_meas + 0.5 * (g_phys - g_meas), 0.0, 1.0))
            prev_st = ctx.stage
            ctx.update(g_meas, g_cmd, ee_cur)
            if k % 15 == 0 or ctx.stage != prev_st:
                print(
                    f"  tick {k:3d} | stage={ctx.stage} | ee={(ee_cur*100).round(2)} cm | "
                    f"act={a.round(2)} | g_cmd={g_cmd:.1f} g_meas={g_meas:.2f} | ik_ok={ik.success}"
                )
            if ctx.stage == 2:
                u_a = radial_unit(A)
                ret = np.array([A[0] - 0.055 * np.cos(pitch) * u_a[0], A[1] - 0.055 * np.cos(pitch) * u_a[1], (ctx.z_grasp_rec + JENGA_H) + 0.055 * np.sin(pitch)])
                if np.linalg.norm(ret - ee_cur) < 0.012:
                    print(f"[DRY-RUN PASS] Policy completed full pick->stack->retreat in {k+1} ticks! (stage=2)")
                    break
        return

    # --- Real Hardware Execution ---
    robot = RealOpenManipulatorX(port=args.port, move_time_ms=2500)
    try:
        q0, g0 = robot.read_status()
        tcp0, _ = kin.forward_kinematics(q0)
        print(f"Connected to {args.port} | TCP={(tcp0*100).round(2)} cm | Gripper ticks={g0}")
        robot.check_health_and_configure()

        # 1) Tuck back & capture C270 3D Jenga positions
        if args.image:
            bgr = cv2.imread(args.image)
            if bgr is None:
                raise RuntimeError(f"Cannot read {args.image}")
        else:
            confirm("카메라 촬영을 위해 로봇팔을 뒤로 천천히(2.5초) 접고 C270으로 보드를 촬영합니다.", args.yes)
            robot.set_arm_goal(SCAN_Q)
            time.sleep(0.35)
            bgr = capture_c270_frame(camera_index=args.camera)

        debug_img = PROJECT_ROOT / "outputs" / "real_cam" / "bc_live_detected.png"
        blocks, _ = detect_jengas_on_30cm_board(
            bgr=bgr,
            base_offset_x_cm=args.base_offset_x,
            base_offset_y_cm=args.base_offset_y,
            save_debug_path=debug_img,
        )
        print(f"\n[C270 Vision] Detected {len(blocks)} block(s) (saved {debug_img}):")
        for b in blocks:
            print(f"  Block #{b.index}: board=({b.board_xy_cm[0]:.2f}, {b.board_xy_cm[1]:+.2f}) cm -> robot=({b.robot_xy_m[0]*100:.2f}, {b.robot_xy_m[1]*100:+.2f}) cm")
        if len(blocks) < 2:
            raise RuntimeError("Need 2 standing Jenga blocks (#1 left base, #2 right pick) on the white board!")

        base_blk = blocks[0]  # A (left base)
        pick_blk = blocks[1]  # B (right pick)
        A = np.array(base_blk.robot_xy_m, dtype=np.float64)
        B = np.array(pick_blk.robot_xy_m, dtype=np.float64)
        pitch = choose_pitch_for_ab(kin, A, B, args.pitch_deg)
        print(f"[BC Setup] Base A={(A*100).round(2)} cm | Pick B={(B*100).round(2)} cm | pitch={np.rad2deg(pitch):.1f} deg")

        confirm("학습된 모방학습(BC+DAgger) 정책을 실물 OpenMANIPULATOR-X에서 실행합니다. (비상 시 Ctrl+C)", args.yes)

        # 2) Move gently to BC training start posture ([18.5, 0, 17.0] cm at chosen pitch, gripper wide open!)
        print("1) BC 학습 시작 자세([18.5, 0.0, 17.0] cm) 이동 & 그리퍼 열기")
        robot.set_arm_goal(HOME_Q)
        robot.set_gripper_ticks(args.gripper_open, wait_s=1.0)
        ik_start = kin.solve_ik(np.array([0.185, 0.0, 0.170]), pitch=pitch, q_init=HOME_Q)
        if ik_start.success:
            robot.set_arm_goal(ik_start.q)

        # Configure smooth real-time micro-blending profile for policy loop
        robot._set_arm_profile(int(round(args.dt * 1600)), int(round(args.dt * 450)))

        ctx = BCCtx(A=A, B=B)
        q_meas, g_ticks = robot.read_status()
        ee_meas, _ = kin.forward_kinematics(q_meas)
        ee_target = ee_meas.copy()
        q_ctrl = q_meas.copy()
        g_cmd = 1.0
        last_grip_sent: Optional[int] = None
        max_dq_tick = args.max_joint_speed * args.dt

        vs_done = False
        calib_vs = BoardCalibration.load(DEFAULT_CALIB_PATH) if DEFAULT_CALIB_PATH.exists() else None
        i_base: Optional[np.ndarray] = None
        baseline_currs = []
        touch_hits = 0
        force_release = False

        print(f"2) 모방학습(BC+DAgger) 실시간 폐루프 제어 시작 (dt={args.dt:.2f}s, max_ticks={args.max_ticks})")
        for k in range(args.max_ticks):
            t_tick = time.perf_counter()

            # Read real encoder feedback
            q_meas, g_ticks = robot.read_status()
            ee_meas, _ = kin.forward_kinematics(q_meas)
            g_meas = ticks_to_grip_norm(g_ticks, args.gripper_open, args.gripper_close)

            prev_stage = ctx.stage
            ctx.update(g_meas, g_cmd, ee_meas)
            if ctx.stage != prev_stage:
                print(
                    f"  [t={k:3d}] >>> STAGE {prev_stage} -> {ctx.stage} "
                    f"(ee={(ee_meas*100).round(2)} cm, z_grasp_rec={ctx.z_grasp_rec*100:.2f} cm, off={(ctx.off*1000).round(1)} mm)"
                )

            # Optional real-hardware assist #1: one-shot C270 visual-servo refinement of ctx.off right above #1!
            # The BC neural network STILL drives the motion — we only refine the held-block offset using real vision!
            if (
                not args.no_assist
                and not args.image
                and not vs_done
                and calib_vs is not None
                and ctx.stage == 1
                and ee_meas[2] > (ctx.z_grasp_rec + JENGA_H + 0.015)
                and float(np.linalg.norm((A + ctx.off) - ee_meas[:2])) < 0.022
            ):
                vs_done = True
                time.sleep(0.3)
                ab_bgr = capture_c270_frame(camera_index=args.camera)
                z_held_top_cm = (ee_meas[2] - ctx.z_grasp_rec) * 100.0 + 7.5
                held_xy = detect_held_jenga_xy_at_height(
                    ab_bgr,
                    calib_vs,
                    base_board_xy_cm=base_blk.board_xy_cm,
                    z_held_top_cm=z_held_top_cm,
                    save_debug_path=PROJECT_ROOT / "outputs" / "real_cam" / "bc_above_base_vs.png",
                )
                if held_xy is not None:
                    err_x_m = (held_xy[0] - base_blk.board_xy_cm[0]) / 100.0
                    err_y_m = (held_xy[1] - base_blk.board_xy_cm[1]) / 100.0
                    # Adjust ctx.off so policy drives the held Jenga dead-center onto A!
                    adj = np.clip(np.array([-err_x_m, -err_y_m]), -0.020, 0.020)
                    ctx.off = ctx.off + adj
                    print(
                        f"  [BC Visual-Servo] 들린 젠가 실측 오차=({err_x_m*1000:+.1f}, {err_y_m*1000:+.1f}) mm "
                        f"-> BC 정책 오프셋 자동 보정!"
                    )

            # Optional real-hardware assist #2: XM430 current touch-down safety guard during Stage 1 final descent!
            if not args.no_assist and ctx.stage == 1 and float(np.linalg.norm((A + ctx.off) - ee_meas[:2])) < 0.010:
                currs = robot.read_arm_currents()
                z_exp = ctx.z_grasp_rec + JENGA_H
                if ee_meas[2] > z_exp + 0.015:
                    baseline_currs.append(currs)
                else:
                    if i_base is None:
                        i_base = np.median(baseline_currs, axis=0) if baseline_currs else currs.copy()
                    di_sum = float(np.sum((currs - i_base)[1:]))
                    if di_sum >= 28.0:
                        touch_hits += 1
                    else:
                        touch_hits = 0
                    if touch_hits >= 2 and not force_release:
                        print(f"  [BC Touch-Down Guard] 접촉 감지(dI_sum={di_sum:+.1f}) -> 부드럽게 놓기 전환!")
                        force_release = True

            # Build 18-dim observation & query LEARNED BC+DAgger neural network!
            obs = build_obs_18(ee_meas, ee_target, g_meas, g_cmd, ctx)
            delta_norm, g_pol = policy(obs)

            if force_release and ctx.stage == 1:
                delta_norm = np.zeros(3, dtype=np.float64)
                g_pol = 1.0

            g_cmd = float(g_pol)
            ee_target = np.clip(ee_target + delta_norm * MAX_DELTA, WS_LOW, WS_HIGH)
            # Anti-windup: keep commanded target within 25 mm of measured FK so speed caps never saturate obs
            ee_target = ee_meas + np.clip(ee_target - ee_meas, -0.025, 0.025)
            ik = kin.solve_ik(ee_target, pitch=pitch, q_init=q_ctrl)
            if ik.success:
                q_ctrl = ik.q
            q_cmd = q_meas + np.clip(q_ctrl - q_meas, -max_dq_tick, max_dq_tick)
            q_cmd = np.clip(q_cmd, JOINT_LOWER, JOINT_UPPER)

            # Send smooth arm command
            for dxl_id, angle in zip(ARM_IDS, q_cmd):
                robot.pk.write4ByteTxRx(robot.ph, dxl_id, ADDR_GOAL_POSITION, rad_to_ticks(float(angle)))

            # Send binary gripper command only when changed
            want_ticks = args.gripper_close if g_cmd < 0.5 else args.gripper_open
            if last_grip_sent != want_ticks:
                robot.pk.write4ByteTxRx(robot.ph, 15, ADDR_GOAL_POSITION, want_ticks)
                last_grip_sent = want_ticks
                print(f"  [t={k:3d}] Gripper -> {'CLOSE' if g_cmd < 0.5 else 'OPEN'} ({want_ticks} ticks)")

            if k % 8 == 0:
                print(
                    f"  t={k:3d} | st={ctx.stage} | ee={(ee_meas*100).round(2)} cm | "
                    f"act={delta_norm.round(2)} | g={g_meas:.2f} | ik={ik.success}"
                )

            # Check completion (released + retreated cleanly back & up)
            if ctx.stage == 2:
                u_a = radial_unit(A)
                retreat = np.array(
                    [
                        A[0] - 0.055 * np.cos(pitch) * u_a[0],
                        A[1] - 0.055 * np.cos(pitch) * u_a[1],
                        (ctx.z_grasp_rec + JENGA_H) + 0.055 * np.sin(pitch),
                    ]
                )
                if float(np.linalg.norm(retreat - ee_meas)) < 0.015:
                    print(f"\n[BC 완료] 학습된 정책이 {k+1}틱 만에 파지·운반·쌓기·후퇴를 완료했습니다!")
                    break

            rem = args.dt - (time.perf_counter() - t_tick)
            if rem > 0:
                time.sleep(rem)

        robot._set_arm_profile(robot.move_time_ms, robot.accel_time_ms)
        print("3) HOME 복귀")
        robot.set_arm_goal(HOME_Q)
        if not args.image:
            time.sleep(0.3)
            after_bgr = capture_c270_frame(camera_index=args.camera)
            after_path = PROJECT_ROOT / "outputs" / "real_cam" / "bc_stack_after.png"
            cv2.imwrite(str(after_path), cv2.rotate(after_bgr, cv2.ROTATE_180))
            print(f"[OK] BC stack-after photo saved to {after_path}")

    except KeyboardInterrupt:
        print("\n[EMERGENCY STOP] Ctrl+C 감지 — 현재 위치에서 즉시 정지합니다.")
    finally:
        robot.close()


if __name__ == "__main__":
    main()

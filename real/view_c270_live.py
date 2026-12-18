"""Zero-Flicker Live Logitech C270 Viewer with Locked 30x30 cm Board Calibration & Jenga Tracking.

Controls inside window:
  - 'c' : Manual 4-corner click calibration (click TL -> TR -> BR -> BL on white board to lock forever!)
  - 'a' : Auto-detect 4 corners via Sobel and save to real/board_calibration.json
  - 's' : Save current annotated snapshot
  - 'q' / Esc : Quit

Usage:
    cd /Users/motebook/omx_pick_and_place
    .venv/bin/python real/view_c270_live.py --cam-height-cm 64.0
"""

import argparse
from pathlib import Path
import sys
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "real"))

from c270_vision import (
    DEFAULT_CALIB_PATH,
    BoardCalibration,
    JengaTracker,
    auto_detect_board_corners,
    detect_jengas_with_calib,
    draw_board_grid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-Flicker Live C270 Top-View Viewer")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--cam-height-cm", type=float, default=64.0)
    parser.add_argument("--base-offset-x", type=float, default=-1.2)
    parser.add_argument("--base-offset-y", type=float, default=1.5)
    parser.add_argument("--no-rotate", action="store_true", help="Disable 180-deg image rotation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    rotate_180 = not args.no_rotate
    calib: BoardCalibration
    if DEFAULT_CALIB_PATH.exists():
        calib = BoardCalibration.load(DEFAULT_CALIB_PATH)
        calib.cam_height_cm = args.cam_height_cm
        calib.base_offset_x_cm = args.base_offset_x
        calib.base_offset_y_cm = args.base_offset_y
        calib.rotate_180 = rotate_180
        print(f"[Loaded] Locked board calibration from {DEFAULT_CALIB_PATH}")
    else:
        ok, frame = cap.read()
        oriented = cv2.rotate(frame, cv2.ROTATE_180) if rotate_180 else frame
        corners = auto_detect_board_corners(oriented)
        calib = BoardCalibration(
            corners_px=corners,
            image_size=(oriented.shape[1], oriented.shape[0]),
            cam_height_cm=args.cam_height_cm,
            base_offset_x_cm=args.base_offset_x,
            base_offset_y_cm=args.base_offset_y,
            rotate_180=rotate_180,
        )
        calib.save(DEFAULT_CALIB_PATH)
        print(f"[Auto-Calibrated] Saved initial board corners to {DEFAULT_CALIB_PATH}")

    tracker = JengaTracker(alpha=0.35, max_missed=8)
    win = "Logitech C270 Top-View [LOCKED] (c: click 4 corners | a: auto-calib | s: snap | q: quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1024, 576)

    click_mode = False
    clicked_pts = []
    corner_labels = ["TL (Top-Left)", "TR (Top-Right)", "BR (Bottom-Right)", "BL (Bottom-Left)"]

    def on_mouse(event, x, y, flags, param):
        nonlocal click_mode, clicked_pts
        if click_mode and event == cv2.EVENT_LBUTTONDOWN:
            clicked_pts.append([float(x), float(y)])
            print(f"  Clicked {corner_labels[len(clicked_pts)-1]}: ({x}, {y})")
            if len(clicked_pts) == 4:
                calib.corners_px = np.array(clicked_pts, dtype=np.float32)
                calib.save(DEFAULT_CALIB_PATH)
                print(f"[OK] Saved manual 4-corner calibration to {DEFAULT_CALIB_PATH}!")
                click_mode = False
                clicked_pts = []

    cv2.setMouseCallback(win, on_mouse)
    snap_idx = 0

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok or raw_frame is None:
                continue

            if click_mode:
                vis = cv2.rotate(raw_frame, cv2.ROTATE_180) if calib.rotate_180 else raw_frame.copy()
                for idx, pt in enumerate(clicked_pts):
                    cv2.circle(vis, (int(pt[0]), int(pt[1])), 7, (0, 255, 255), -1)
                    cv2.putText(vis, str(idx + 1), (int(pt[0]) + 8, int(pt[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                msg = f"CLICK CORNER {len(clicked_pts)+1}/4: {corner_labels[len(clicked_pts)]} (Esc to cancel)"
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 48), (20, 20, 20), -1)
                cv2.putText(vis, msg, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, vis)
            else:
                raw_dets, _ = detect_jengas_with_calib(raw_frame, calib, save_debug_path=None, draw_grid=False)
                smooth_dets = tracker.update(raw_dets)

                vis = cv2.rotate(raw_frame, cv2.ROTATE_180) if calib.rotate_180 else raw_frame.copy()
                draw_board_grid(vis, calib, calib.homography())

                for det in smooth_dets:
                    cv2.polylines(vis, [det.box_pts], True, (0, 230, 0), 2, cv2.LINE_AA)
                    u, v = int(round(det.pixel_uv[0])), int(round(det.pixel_uv[1]))
                    cv2.circle(vis, (u, v), 5, (0, 255, 255), -1)
                    lbl = f"#{det.index} B({det.board_xy_cm[0]:.1f},{det.board_xy_cm[1]:+.1f}) R({det.robot_xy_m[0]*100:.1f},{det.robot_xy_m[1]*100:+.1f})cm"
                    cv2.putText(vis, lbl, (max(8, u - 95), max(26, v - 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 240, 0), 2, cv2.LINE_AA)

                banner = (
                    f"LOCKED 30x30cm | H={calib.cam_height_cm:.0f}cm | Blocks={len(smooth_dets)} | "
                    f"Keys: [c]Click-4-Corners [a]Auto [s]Snap [q]Quit"
                )
                cv2.rectangle(vis, (0, 0), (vis.shape[1], 40), (20, 20, 20), -1)
                cv2.putText(vis, banner, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 245, 255), 2, cv2.LINE_AA)
                cv2.imshow(win, vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or (key == 27 and not click_mode):
                break
            if key == 27 and click_mode:
                click_mode = False
                clicked_pts = []
            elif key == ord("c"):
                click_mode = True
                clicked_pts = []
                print("[Manual Calibration] Click TL -> TR -> BR -> BL corners of the white 30x30 cm board.")
            elif key == ord("a"):
                oriented = cv2.rotate(raw_frame, cv2.ROTATE_180) if calib.rotate_180 else raw_frame
                try:
                    calib.corners_px = auto_detect_board_corners(oriented)
                    calib.save(DEFAULT_CALIB_PATH)
                    print(f"[Auto-Calibrated] Updated & saved {DEFAULT_CALIB_PATH}")
                except Exception as exc:
                    print(f"[WARN] Auto-calibration failed: {exc}")
            elif key == ord("s"):
                snap_idx += 1
                out = PROJECT_ROOT / "outputs" / "real_cam" / f"manual_snap_{snap_idx}.png"
                cv2.imwrite(str(out), vis)
                print(f"[Saved] {out}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

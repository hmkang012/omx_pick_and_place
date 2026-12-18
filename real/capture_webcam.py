"""Capture snapshots from all connected macOS/USB webcams (Logitech C270, etc.).

Run in your macOS Terminal (click 'Allow' if macOS asks for Camera permission):
    cd /Users/motebook/omx_pick_and_place
    .venv/bin/python real/capture_webcam.py
"""

from pathlib import Path
import time
import cv2

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "real_cam"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    saved = []
    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        time.sleep(0.5)
        ok, frame = False, None
        for _ in range(12):
            ok, frame = cap.read()
            time.sleep(0.05)
        cap.release()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            out_path = OUT_DIR / f"cam_{idx}.png"
            cv2.imwrite(str(out_path), frame)
            saved.append((idx, w, h, out_path))
            print(f"[OK] Camera index {idx}: {w}x{h} saved to {out_path}")
        else:
            print(f"[WARN] Camera index {idx}: opened but failed to grab frame")

    if not saved:
        print(
            "\nNo camera frames captured. On macOS, grant Camera permission to Terminal in:\n"
            "  System Settings -> Privacy & Security -> Camera"
        )
    else:
        print(f"\nCaptured {len(saved)} camera(s). Tell the assistant '찍었어' so it can inspect them!")


if __name__ == "__main__":
    main()

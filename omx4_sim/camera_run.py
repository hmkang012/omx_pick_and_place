#!/usr/bin/env python3
"""Wrist camera (eye-in-hand): the arm goes to a fixed OBSERVATION POSE, the camera looks at the table, finds both
dominoes, then the learned policy stacks them.   Run on the LAPTOP (not in the container).
Robot side (inside the container, /root): arm_pose.py + ros_policy.py.
  python3 camera_run.py cams                 # which camera index is the wrist webcam (saves cam_N.jpg)
  python3 camera_run.py preview --cam 2      # live view (q = quit) while you jog the arm with teleop to a good observation pose
  python3 camera_run.py calib   --cam 2      # once per observation pose: empty-table photo + >=5 photos of one standing domino with measured x y
  python3 camera_run.py detect  --cam 2      # arm goes to the observation pose, you place dominoes, prints B / A positions
  python3 camera_run.py run     --cam 2 [--dry]   # detect + start ros_policy.py (--dry = robot does not move)
Coordinates: origin = robot base (joint1 axis), x forward, y left, metres.  ** Not tested with a real camera by the author. **"""
import sys, json, argparse, subprocess, numpy as np, cv2
import domino_vision as dv

def make_grab(cam, w=1280, h=720, settle=25):
    def grab():
        cap = cv2.VideoCapture(int(cam) if str(cam).isdigit() else cam)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        for _ in range(settle): cap.read()                              # let auto-exposure settle
        ok, f = cap.read(); cap.release()
        if not ok: sys.exit(f"cannot read camera {cam} (python3 camera_run.py cams)")
        return f[:, :, ::-1].copy()                                     # RGB
    return grab

def blobs(img, ref, H, thr, lo, hi):
    """Dark-object detector that survives auto-exposure changes: a pixel counts if it was bright in the empty-table
    reference (so the static black gripper is ignored) and is now darker than expected by >= thr % (global gain removed)."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0)
    r = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 0)
    ratio = (g + 5) / (r + 5); bright = r > 90; ok = bright & (g > 70)
    gain = float(np.median(ratio[ok])) if ok.sum() > 1000 else 1.0
    m = (bright & (ratio < gain * (1 - thr / 100.0))).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m); out = []
    for i in range(1, n):
        ar = int(stats[i, cv2.CC_STAT_AREA])
        if lo <= ar <= hi:
            cx, cy = map(float, cent[i]); out.append(dict(xy=dv.px_to_world(H, [[cx, cy]])[0], area=ar, px=(cx, cy)))
    cv2.imwrite("last_mask.png", m)
    return sorted(out, key=lambda q: (q["xy"][0], q["xy"][1]))

def calibrate(grab, ask, thr=45, lo=60, hi=60000, min_points=5):
    ask("Arm is at the observation pose. REMOVE all dominoes, then press Enter (empty-table reference photo) ... ")
    ref = grab(); px, xy = [], []
    while True:
        s = ask(f"[{len(px)} done] stand ONE domino somewhere in the camera view, measure its centre from the base axis, type 'x y' in cm (x forward, y left; empty line = finish) ... ").strip()
        if not s:
            if len(px) >= min_points: break
            print(f"need at least {min_points} points"); continue
        try: x, y = [float(t) / 100 for t in s.replace(",", " ").split()]
        except ValueError: print("format example: 15 -4   (x=15 cm, y=-4 cm)"); continue
        ask("  -> remove the ruler / hands from the camera view (only the domino stays), then press Enter to take the photo ... ")
        img = grab(); d = blobs(img, ref, np.eye(3), thr, lo, hi)
        if len(d) != 1:
            cv2.imwrite("calib_fail.png", img[:, :, ::-1]); cv2.imwrite("calib_ref.png", ref[:, :, ::-1]); print(f"expected 1 blob, found {len(d)} (areas {[b['area'] for b in d]}); saved calib_fail.png, calib_ref.png, last_mask.png -> adjust --thr/--min-area or the lighting, try again"); continue
        px.append(d[0]["px"]); xy.append((x, y)); print(f"  point {len(px)}: pixel {np.round(d[0]['px'], 1)} area {d[0]['area']}")
    H = dv.fit_homography(px, xy)
    err = np.linalg.norm(dv.px_to_world(H, px) - np.array(xy), axis=1) * 1000
    print(f"calibration residual per point [mm]: {err.round(1)}   (worst {err.max():.1f})")
    if err.max() > 5: print("WARNING: residual > 5 mm -> re-measure that point's x y (or the camera/arm moved); redo calib")
    return H, ref, px, xy

def find_two(img, ref, H, thr=45, lo=60, hi=60000):
    d = blobs(img, ref, H, thr, lo, hi)
    if len(d) != 2: sys.exit(f"expected 2 dominoes, found {len(d)} (areas {[b['area'] for b in d]}); use --thr / --min-area / --max-area; keep them apart, not one behind the other")
    d.sort(key=lambda r: -np.hypot(*r["xy"]))
    return d[0], d[1]                                                   # B (farther, picked), A (nearer, base)

def overlay(img, B, A, path="detect_view.png"):
    v = img[:, :, ::-1].copy()
    for name, r, col in (("B pick", B, (0, 0, 255)), ("A base", A, (255, 120, 0))):
        u, w = map(int, r["px"]); cv2.circle(v, (u, w), 14, col, 2)
        cv2.putText(v, f"{name} x={r['xy'][0]:.3f} y={r['xy'][1]:.3f}", (max(0, u - 90), max(20, w - 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.imwrite(path, v)
    try: cv2.imshow("detect", v); cv2.waitKey(1500); cv2.destroyAllWindows()
    except Exception: pass

def dexec(container, cmd):
    return subprocess.call(["docker", "exec", "-it", container, "bash", "-ic", f"cd /root && {cmd}"])

def goto_obs(a):
    if dexec(a.container, "python3 arm_pose.py goto") != 0: sys.exit("arm_pose.py goto failed (was 'arm_pose.py save' done? are rmw_zenohd + bringup running?)")

def cams():
    for i in range(6):
        cap = cv2.VideoCapture(i); ok = cap.isOpened()
        if ok:
            for _ in range(5): cap.read()
            ok, f = cap.read()
        cap.release()
        if ok: cv2.imwrite(f"cam_{i}.jpg", f); print(f"camera {i}: OK {f.shape[1]}x{f.shape[0]} -> cam_{i}.jpg")
        else: print(f"camera {i}: -")

def preview(cam):
    cap = cv2.VideoCapture(int(cam) if str(cam).isdigit() else cam); cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    while True:
        ok, f = cap.read()
        if not ok: sys.exit("cannot read camera")
        cv2.imshow("preview (q = quit)", f)
        if cv2.waitKey(1) & 255 in (ord("q"), 27): break
    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["cams", "preview", "calib", "detect", "run"])
    ap.add_argument("--cam", default="0"); ap.add_argument("--thr", type=int, default=35)
    ap.add_argument("--min-area", type=int, default=60); ap.add_argument("--max-area", type=int, default=60000)
    ap.add_argument("--container", default="open_manipulator"); ap.add_argument("--slow", default="4"); ap.add_argument("--speed", default="0.4")
    ap.add_argument("--dry", action="store_true", help="run: ros_policy.py --dry-run (robot does not move)")
    ap.add_argument("--newref", action="store_true", help="retake the empty-table photo now instead of using ref.png from calib")
    ap.add_argument("--no-move", action="store_true", help="do not send the arm to the observation pose (it is already there)")
    a = ap.parse_args()
    if a.mode == "cams": cams(); sys.exit()
    if a.mode == "preview": preview(a.cam); sys.exit()
    grab = make_grab(a.cam); ask = lambda s: input(s)
    if a.mode == "calib":
        if not a.no_move: goto_obs(a)
        H, ref, px, xy = calibrate(grab, ask, thr=a.thr, lo=a.min_area, hi=a.max_area)
        np.save("H.npy", H); cv2.imwrite("ref.png", ref[:, :, ::-1]); json.dump({"px": px, "xy": xy}, open("calib_points.json", "w")); print("saved H.npy, ref.png"); sys.exit()
    H = np.load("H.npy")
    if not a.no_move: goto_obs(a)
    if a.newref: input("Remove all dominoes, Enter (empty-table photo) ... "); ref = grab()
    else: ref = cv2.imread("ref.png")[:, :, ::-1].copy()
    input("Place the two dominoes (standing, facing the robot, >= 7 cm apart, not one behind the other seen from the camera), Enter ... ")
    img = grab(); B, A = find_two(img, ref, H, a.thr, a.min_area, a.max_area); overlay(img, B, A)
    print(f"B (pick, farther): x={B['xy'][0]:.3f} y={B['xy'][1]:.3f}   A (base, nearer): x={A['xy'][0]:.3f} y={A['xy'][1]:.3f}   (see detect_view.png)")
    if a.mode == "detect": sys.exit()
    if input("Positions look right? Start the robot? (y/N) ").strip().lower() != "y": sys.exit("cancelled")
    mode = "--dry-run" if a.dry else f"--run --slow {a.slow} --max-joint-speed {a.speed}"
    cmd = f"python3 ros_policy.py --b {B['xy'][0]:.4f} {B['xy'][1]:.4f} --a {A['xy'][0]:.4f} {A['xy'][1]:.4f} {mode}"
    sys.exit(dexec(a.container, cmd))

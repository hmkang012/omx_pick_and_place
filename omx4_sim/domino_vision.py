"""Overhead-camera domino detection (OpenCV, no learning) + pixel->robot-xy homography.

Real setup:  1) park the arm out of the picture (VISION_EE), 2) take a REFERENCE photo of the empty table once,
             3) calibrate: click/detect >=4 points with known robot xy (ArUco, ruler, or touch with the gripper tip),
             4) per run: photo -> detect() -> (x, y) of each domino in robot-base coordinates [m].
Works for any domino colour because it uses background subtraction instead of colour thresholds."""
import numpy as np, cv2


def fit_homography(px_pts, world_xy):
    """px_pts: Nx2 pixel coords, world_xy: Nx2 robot xy [m] measured at the height of the thing you detect."""
    H, _ = cv2.findHomography(np.asarray(px_pts, np.float32), np.asarray(world_xy, np.float32), 0)
    return H


def px_to_world(H, uv):
    p = cv2.perspectiveTransform(np.asarray(uv, np.float32).reshape(-1, 1, 2), H)
    return p.reshape(-1, 2)


def detect(img_rgb, ref_rgb, H, thr=35, min_area=60, max_area=2500, mask_out=None):
    """Return list of dicts (sorted by robot-x then y): world xy [m], yaw of the long axis in the image [deg], area, px."""
    d = cv2.absdiff(img_rgb, ref_rgb).max(axis=2)
    m = (d > thr).astype(np.uint8) * 255
    if mask_out is not None:
        m[mask_out] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if not (min_area <= a <= max_area):
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.stack([xs, ys], 1).astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        if w < h:
            ang += 90
        xy = px_to_world(H, [[cx, cy]])[0]
        out.append(dict(xy=xy, yaw_img_deg=float(ang % 180), area=int(a), px=(float(cx), float(cy)), mask=(lab == i)))
    return sorted(out, key=lambda r: (r["xy"][0], r["xy"][1]))

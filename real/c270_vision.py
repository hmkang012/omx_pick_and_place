"""Production-grade Overhead Logitech C270 Vision Pipeline for 30x30 cm Platform + Jenga.

Key stability upgrades (zero flickering):
  1. Persistent fixed-camera board calibration (`real/board_calibration.json`) — never
     re-detects the 4 static board corners on every video frame!
  2. Illumination-invariant CIE-LAB (`b*` warm-wood chroma channel) + HSV + physical area
     (25 x 15 mm = 3.75 cm^2) + rectangularity + dark-side adjacency filtering.
  3. Temporal EMA smoothing + hysteresis tracker (`JengaTracker`) for rock-solid live UI.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time
import cv2
import numpy as np

REAL_DIR = Path(__file__).resolve().parent
DEFAULT_CALIB_PATH = REAL_DIR / "board_calibration.json"


@dataclass
class BoardCalibration:
    corners_px: np.ndarray          # (4, 2) float32: TL, TR, BR, BL in rotated image
    image_size: Tuple[int, int]     # (width, height)
    board_size_cm: float = 30.0
    cam_height_cm: float = 64.0
    jenga_height_cm: float = 7.5
    base_offset_x_cm: float = 2.0
    base_offset_y_cm: float = 0.0
    rotate_180: bool = True

    def homography(self) -> np.ndarray:
        half = self.board_size_cm / 2.0
        dst_pts = np.array(
            [
                [self.board_size_cm, +half],  # TL
                [self.board_size_cm, -half],  # TR
                [0.0, -half],                 # BR
                [0.0, +half],                 # BL
            ],
            dtype=np.float32,
        )
        H_mat, _ = cv2.findHomography(self.corners_px.astype(np.float32), dst_pts)
        return H_mat

    def solve_camera_pose(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve exact 3D camera pose (K, R, tvec, rvec, cam_pos_board_cm) from the 30x30 cm square via solvePnP.

        Eliminates ALL camera-tilt & camera-height parallax errors automatically!
        Uses Logitech C270 55-deg diagonal FOV focal length (f = 1412 px at 1280x720, scaled by width).
        """
        w_img, h_img = float(self.image_size[0]), float(self.image_size[1])
        f_px = 1412.0 * (w_img / 1280.0)
        K = np.array([[f_px, 0.0, w_img / 2.0], [0.0, f_px, h_img / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        s = self.board_size_cm
        half = s / 2.0
        obj_pts = np.array([[s, +half, 0.0], [s, -half, 0.0], [0.0, -half, 0.0], [0.0, +half, 0.0]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, self.corners_px.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            raise RuntimeError("solvePnP failed on locked board corners.")
        R, _ = cv2.Rodrigues(rvec)
        cam_pos = (-R.T @ tvec).ravel()
        return K, R, tvec, rvec, cam_pos

    def save(self, path: Path = DEFAULT_CALIB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "corners_px": self.corners_px.tolist(),
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "board_size_cm": float(self.board_size_cm),
            "cam_height_cm": float(self.cam_height_cm),
            "jenga_height_cm": float(self.jenga_height_cm),
            "base_offset_x_cm": float(self.base_offset_x_cm),
            "base_offset_y_cm": float(self.base_offset_y_cm),
            "rotate_180": bool(self.rotate_180),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_CALIB_PATH) -> "BoardCalibration":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            corners_px=np.array(data["corners_px"], dtype=np.float32),
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            board_size_cm=float(data.get("board_size_cm", 30.0)),
            cam_height_cm=float(data.get("cam_height_cm", 64.0)),
            jenga_height_cm=float(data.get("jenga_height_cm", 7.5)),
            base_offset_x_cm=float(data.get("base_offset_x_cm", 2.0)),
            base_offset_y_cm=float(data.get("base_offset_y_cm", 0.0)),
            rotate_180=bool(data.get("rotate_180", True)),
        )


@dataclass
class DetectedRealJenga:
    index: int
    pixel_uv: Tuple[float, float]
    board_xy_cm: Tuple[float, float]
    robot_xy_m: Tuple[float, float]
    area_cm2: float
    box_pts: np.ndarray  # (4, 2) int32 rotated bounding box in image coordinates


def capture_c270_frame(camera_index: int = 0, width: int = 1280, height: int = 720) -> np.ndarray:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {camera_index}. "
            "Run from macOS Terminal with Camera permission enabled."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    time.sleep(0.4)
    ok, frame = False, None
    for _ in range(10):
        ok, frame = cap.read()
        time.sleep(0.04)
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Camera {camera_index} opened but failed to read frame.")
    return frame


def auto_detect_board_corners(bgr_oriented: np.ndarray) -> np.ndarray:
    """Detect the 4 corners (TL, TR, BR, BL) of the 30x30 cm white board via Sobel 4-edge intersection."""
    h_img, w_img = bgr_oriented.shape[:2]
    gray = cv2.cvtColor(bgr_oriented, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)

    def _fit_line(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """Closed-form centered linear fit y = m*x + b (immune to macOS Accelerate polyfit quirks)."""
        xm, ym = float(x.mean()), float(y.mean())
        dx = x - xm
        denom = float(np.sum(dx * dx))
        if denom < 1e-9:
            return 0.0, ym
        m = float(np.sum(dx * (y - ym)) / denom)
        return m, ym - m * xm

    def _fit_v(u0: int, u1: int, v0: int, v1: int, positive: bool) -> Tuple[float, float]:
        sub = gx[v0:v1, u0:u1]
        vs, us = [], []
        for dv in range(0, sub.shape[0], 3):
            row = sub[dv]
            idx = int(np.argmax(row) if positive else np.argmin(row))
            val = float(row[idx] if positive else -row[idx])
            if val > 35.0:
                vs.append(v0 + dv)
                us.append(u0 + idx)
        if len(us) < 6:
            raise RuntimeError("Vertical board edge not clearly visible.")
        vs_arr, us_arr = np.array(vs, dtype=np.float64), np.array(us, dtype=np.float64)
        for _ in range(4):
            a, b = _fit_line(vs_arr, us_arr)
            res = np.abs(us_arr - (a * vs_arr + b))
            keep = res <= max(2.0, float(np.percentile(res, 70)))
            if int(keep.sum()) >= 5:
                vs_arr, us_arr = vs_arr[keep], us_arr[keep]
        return _fit_line(vs_arr, us_arr)

    def _fit_h_ranges(u_ranges: List[Tuple[int, int]], v0: int, v1: int, positive: bool) -> Tuple[float, float]:
        us, vs = [], []
        for u0, u1 in u_ranges:
            u0 = max(0, min(w_img - 1, u0))
            u1 = max(u0 + 1, min(w_img, u1))
            sub = gy[v0:v1, u0:u1]
            for du in range(0, sub.shape[1], 3):
                col = sub[:, du]
                idx = int(np.argmax(col) if positive else np.argmin(col))
                val = float(col[idx] if positive else -col[idx])
                if val > 35.0:
                    us.append(u0 + du)
                    vs.append(v0 + idx)
        if len(us) < 6:
            raise RuntimeError("Horizontal board edge not clearly visible.")
        us_arr, vs_arr = np.array(us, dtype=np.float64), np.array(vs, dtype=np.float64)
        for _ in range(5):
            c, d = _fit_line(us_arr, vs_arr)
            res = np.abs(vs_arr - (c * us_arr + d))
            keep = res <= max(2.0, float(np.percentile(res, 70)))
            if int(keep.sum()) >= 6:
                us_arr, vs_arr = us_arr[keep], vs_arr[keep]
        return _fit_line(us_arr, vs_arr)

    def _intersect(ab: Tuple[float, float], cd: Tuple[float, float]) -> np.ndarray:
        a, b = ab
        c, d = cd
        u = (b + a * d) / (1.0 - a * c)
        v = c * u + d
        return np.array([u, v], dtype=np.float32)

    L = _fit_v(int(0.15 * w_img), int(0.45 * w_img), int(0.15 * h_img), int(0.80 * h_img), positive=True)
    R = _fit_v(int(0.55 * w_img), int(0.90 * w_img), int(0.15 * h_img), int(0.80 * h_img), positive=False)

    # Derive exact horizontal board span from L and R at top/bottom bands
    u_lt = L[0] * (0.15 * h_img) + L[1]
    u_rt = R[0] * (0.15 * h_img) + R[1]
    span_t = u_rt - u_lt
    T = _fit_h_ranges(
        [(int(u_lt + 0.12 * span_t), int(u_rt - 0.12 * span_t))],
        int(0.02 * h_img),
        int(0.32 * h_img),
        positive=True,
    )

    # Sample BOTH left & right wings of bottom edge (skipping robot base in middle!)
    u_lb = L[0] * (0.85 * h_img) + L[1]
    u_rb = R[0] * (0.85 * h_img) + R[1]
    span_b = u_rb - u_lb
    B = _fit_h_ranges(
        [
            (int(u_lb + 0.08 * span_b), int(u_lb + 0.32 * span_b)),
            (int(u_rb - 0.32 * span_b), int(u_rb - 0.08 * span_b)),
        ],
        int(0.68 * h_img),
        int(0.96 * h_img),
        positive=False,
    )

    return np.array([_intersect(L, T), _intersect(R, T), _intersect(R, B), _intersect(L, B)], dtype=np.float32)


def draw_board_grid(vis: np.ndarray, calib: BoardCalibration, H_mat: np.ndarray) -> None:
    """Draw locked 30x30 cm board border + subtle 5 cm metric grid."""
    H_inv = np.linalg.inv(H_mat)

    def board_to_px(x_cm: float, y_cm: float) -> Tuple[int, int]:
        p = H_inv @ np.array([x_cm, y_cm, 1.0], dtype=np.float64)
        return int(round(p[0] / p[2])), int(round(p[1] / p[2]))

    half = calib.board_size_cm / 2.0
    # 5 cm metric grid lines
    for x in range(5, int(calib.board_size_cm), 5):
        cv2.line(vis, board_to_px(x, +half), board_to_px(x, -half), (220, 195, 140), 1, cv2.LINE_AA)
    for y in range(-int(half) + 5, int(half), 5):
        color = (180, 160, 255) if y == 0 else (220, 195, 140)
        cv2.line(vis, board_to_px(0.0, y), board_to_px(calib.board_size_cm, y), color, 1, cv2.LINE_AA)

    cv2.polylines(vis, [calib.corners_px.astype(np.int32)], True, (255, 180, 0), 2, cv2.LINE_AA)
    for label, pt in zip(("TL", "TR", "BR", "BL"), calib.corners_px):
        cv2.circle(vis, (int(pt[0]), int(pt[1])), 5, (0, 200, 255), -1)


def detect_jengas_with_calib(
    bgr_raw: np.ndarray,
    calib: BoardCalibration,
    save_debug_path: Optional[Path] = None,
    draw_grid: bool = True,
) -> Tuple[List[DetectedRealJenga], np.ndarray]:
    """Detect standing wood-top / black-side Jenga blocks using a LOCKED BoardCalibration.

    Uses CIE-LAB b* (warm wood chroma, illumination-invariant!) + rectangularity +
    physical top-face area (~3.75 cm^2) + dark vertical side adjacency.
    """
    bgr = cv2.rotate(bgr_raw, cv2.ROTATE_180) if calib.rotate_180 else bgr_raw.copy()
    h_img, w_img = bgr.shape[:2]
    H_mat = calib.homography()

    def px_to_board_cm(u: float, v: float) -> np.ndarray:
        p = H_mat @ np.array([u, v, 1.0], dtype=np.float64)
        return p[:2] / p[2]

    # Exact 3D camera pose via solvePnP: intersects camera ray with elevated plane z = jenga_height_cm!
    K_mat, R_mat, tvec, rvec, cam_pos = calib.solve_camera_pose()
    K_inv = np.linalg.inv(K_mat)
    cam_height_est = float(max(20.0, abs(cam_pos[2])))
    parallax_scale = (cam_height_est - calib.jenga_height_cm) / cam_height_est

    def px_to_plane_z_cm(u: float, v: float, z_cm: float) -> np.ndarray:
        d_cam = K_inv @ np.array([u, v, 1.0], dtype=np.float64)
        d_world = R_mat.T @ d_cam
        lam = (z_cm - cam_pos[2]) / d_world[2]
        pt3 = cam_pos + lam * d_world
        return pt3[:2]

    # Approximate pixel-to-cm^2 scale at the top-face plane
    p00 = px_to_board_cm(w_img * 0.5, h_img * 0.5)
    p10 = px_to_board_cm(w_img * 0.5 + 10.0, h_img * 0.5)
    p01 = px_to_board_cm(w_img * 0.5, h_img * 0.5 + 10.0)
    cm_per_px = 0.5 * (float(np.linalg.norm(p10 - p00)) + float(np.linalg.norm(p01 - p00))) / 10.0
    cm2_per_px = (cm_per_px * parallax_scale) ** 2

    # Board interior mask (eroded slightly from border)
    board_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    cv2.fillConvexPoly(board_mask, calib.corners_px.astype(np.int32), 255)
    board_mask = cv2.erode(board_mask, np.ones((15, 15), np.uint8))

    # CIE-LAB wood top segmentation: white board/glare/black sides all have b* <= 130; wood has b* >= 133!
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L_ch, a_ch, b_ch = cv2.split(lab)
    wood_lab = cv2.inRange(lab, np.array([75, 118, 133]), np.array([225, 145, 180]))
    dark_side = (L_ch < 110).astype(np.uint8) * 255

    # Also cross-check warm Hue in HSV to reject stray reflections
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    wood_hsv = cv2.inRange(hsv, np.array([10, 22, 65]), np.array([38, 220, 235]))

    wood_mask = cv2.bitwise_and(cv2.bitwise_and(wood_lab, wood_hsv), board_mask)
    wood_mask = cv2.morphologyEx(wood_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    wood_mask = cv2.morphologyEx(wood_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    cnts, _ = cv2.findContours(wood_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ring_kernel = np.ones((13, 13), np.uint8)

    vis = bgr.copy()
    if draw_grid:
        draw_board_grid(vis, calib, H_mat)

    raw_found = []
    for cnt in cnts:
        area_px = float(cv2.contourArea(cnt))
        area_cm2 = area_px * cm2_per_px
        # Real Jenga top face is 2.5 x 1.5 cm = 3.75 cm^2 -> allow [1.4, 7.5] cm^2
        if area_cm2 < 1.4 or area_cm2 > 7.5:
            continue

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw < 10.0 or rh < 10.0:
            continue
        rectangularity = area_px / (rw * rh)
        aspect = max(rw, rh) / min(rw, rh)
        if rectangularity < 0.58 or aspect > 3.2:
            continue

        # Dark vertical side adjacency check (standing black-sided Jenga ALWAYS has dark side pixels next to wood top)
        x, y, w, h = cv2.boundingRect(cnt)
        pad = 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        local_cnt = cnt - np.array([[[x0, y0]]], dtype=cnt.dtype)
        roi_top = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.drawContours(roi_top, [local_cnt], -1, 255, thickness=-1)
        ring = cv2.subtract(cv2.dilate(roi_top, ring_kernel), roi_top)
        ring_px = int(np.count_nonzero(ring))
        if ring_px > 0:
            dark_touch = int(np.count_nonzero(cv2.bitwise_and(ring, dark_side[y0:y1, x0:x1])))
            if (dark_touch / ring_px) < 0.08:
                continue

        M = cv2.moments(cnt)
        if M["m00"] < 1e-6:
            continue
        u = float(M["m10"] / M["m00"])
        v = float(M["m01"] / M["m00"])
        corr_cm = px_to_plane_z_cm(u, v, calib.jenga_height_cm)
        if corr_cm[0] < 5.0:
            continue

        box_pts = np.int32(cv2.boxPoints(rect))
        raw_found.append((corr_cm, (u, v), box_pts, area_cm2))

    raw_found.sort(key=lambda item: -item[0][1])  # Left (+Y) to Right (-Y)

    results: List[DetectedRealJenga] = []
    for idx, (corr_cm, (u, v), box_pts, area_cm2) in enumerate(raw_found, start=1):
        rx = (float(corr_cm[0]) + calib.base_offset_x_cm) / 100.0
        ry = (float(corr_cm[1]) + calib.base_offset_y_cm) / 100.0
        results.append(
            DetectedRealJenga(
                index=idx,
                pixel_uv=(u, v),
                board_xy_cm=(float(corr_cm[0]), float(corr_cm[1])),
                robot_xy_m=(rx, ry),
                area_cm2=area_cm2,
                box_pts=box_pts,
            )
        )
        # Draw 3D vertical Jenga spine (top green -> true base red) to visually verify 3D PnP parallax!
        p_base_img, _ = cv2.projectPoints(np.array([[corr_cm[0], corr_cm[1], 0.0]]), rvec, tvec, K_mat, None)
        pb = tuple(np.round(p_base_img.ravel()).astype(int))
        pt = (int(round(u)), int(round(v)))
        cv2.polylines(vis, [box_pts], True, (0, 230, 0), 2, cv2.LINE_AA)
        cv2.line(vis, pt, pb, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(vis, pt, 4, (0, 255, 0), -1)
        cv2.circle(vis, pb, 5, (0, 0, 255), -1)
        label = f"#{idx} B({corr_cm[0]:.1f},{corr_cm[1]:+.1f}) R({rx*100:.1f},{ry*100:+.1f})cm"
        cv2.putText(
            vis,
            label,
            (max(8, int(u) - 90), max(24, int(v) - 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 235, 0),
            2,
            cv2.LINE_AA,
        )

    if save_debug_path is not None:
        save_debug_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_debug_path), vis)

    return results, vis


class JengaTracker:
    """Temporal EMA smoother + persistence hysteresis (eliminates single-frame flicker/jitter)."""

    def __init__(self, alpha: float = 0.35, max_missed: int = 8, match_dist_cm: float = 2.5) -> None:
        self.alpha = alpha
        self.max_missed = max_missed
        self.match_dist_cm = match_dist_cm
        self._tracks: Dict[int, dict] = {}
        self._next_id = 1

    def update(self, detections: List[DetectedRealJenga]) -> List[DetectedRealJenga]:
        used_tracks = set()
        for det in detections:
            best_tid = None
            best_d = self.match_dist_cm
            for tid, tr in self._tracks.items():
                if tid in used_tracks:
                    continue
                d = float(np.hypot(det.board_xy_cm[0] - tr["bx"], det.board_xy_cm[1] - tr["by"]))
                if d < best_d:
                    best_d = d
                    best_tid = tid

            if best_tid is not None:
                tr = self._tracks[best_tid]
                a = self.alpha
                tr["bx"] = a * det.board_xy_cm[0] + (1 - a) * tr["bx"]
                tr["by"] = a * det.board_xy_cm[1] + (1 - a) * tr["by"]
                tr["rx"] = a * det.robot_xy_m[0] + (1 - a) * tr["rx"]
                tr["ry"] = a * det.robot_xy_m[1] + (1 - a) * tr["ry"]
                tr["u"] = a * det.pixel_uv[0] + (1 - a) * tr["u"]
                tr["v"] = a * det.pixel_uv[1] + (1 - a) * tr["v"]
                tr["box_pts"] = det.box_pts
                tr["area_cm2"] = det.area_cm2
                tr["missed"] = 0
                used_tracks.add(best_tid)
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = {
                    "bx": det.board_xy_cm[0],
                    "by": det.board_xy_cm[1],
                    "rx": det.robot_xy_m[0],
                    "ry": det.robot_xy_m[1],
                    "u": det.pixel_uv[0],
                    "v": det.pixel_uv[1],
                    "box_pts": det.box_pts,
                    "area_cm2": det.area_cm2,
                    "missed": 0,
                }
                used_tracks.add(tid)

        # Age unmatched tracks and prune stale ones
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in used_tracks:
                tr["missed"] += 1
                if tr["missed"] > self.max_missed:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        # Return sorted left (+Y) to right (-Y)
        ordered = sorted(self._tracks.values(), key=lambda t: -t["by"])
        out: List[DetectedRealJenga] = []
        for idx, tr in enumerate(ordered, start=1):
            out.append(
                DetectedRealJenga(
                    index=idx,
                    pixel_uv=(tr["u"], tr["v"]),
                    board_xy_cm=(tr["bx"], tr["by"]),
                    robot_xy_m=(tr["rx"], tr["ry"]),
                    area_cm2=tr["area_cm2"],
                    box_pts=tr["box_pts"],
                )
            )
        return out


def detect_held_jenga_xy_at_height(
    bgr_raw: np.ndarray,
    calib: BoardCalibration,
    base_board_xy_cm: Tuple[float, float],
    z_held_top_cm: float,
    save_debug_path: Optional[Path] = None,
) -> Optional[Tuple[float, float]]:
    """Closed-loop visual servoing helper: locate the HELD Jenga wood top at height z_held_top_cm
    above the white board, cleanly separated from the lower base Jenga (#1 at z=7.5 cm).

    Returns (held_board_x_cm, held_board_y_cm) or None if not cleanly visible.
    """
    bgr = cv2.rotate(bgr_raw, cv2.ROTATE_180) if calib.rotate_180 else bgr_raw.copy()
    K_mat, R_mat, tvec, rvec, cam_pos = calib.solve_camera_pose()
    K_inv = np.linalg.inv(K_mat)
    bx, by = float(base_board_xy_cm[0]), float(base_board_xy_cm[1])

    p_exp_img, _ = cv2.projectPoints(np.array([[bx, by, z_held_top_cm]]), rvec, tvec, K_mat, None)
    p_base_img, _ = cv2.projectPoints(np.array([[bx, by, calib.jenga_height_cm]]), rvec, tvec, K_mat, None)
    u_exp, v_exp = float(p_exp_img.ravel()[0]), float(p_exp_img.ravel()[1])
    u_b1, v_b1 = float(p_base_img.ravel()[0]), float(p_base_img.ravel()[1])

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    wood_mask = cv2.bitwise_and(
        cv2.inRange(lab, np.array([75, 118, 133]), np.array([225, 145, 180])),
        cv2.inRange(hsv, np.array([10, 22, 65]), np.array([38, 220, 235])),
    )
    wood_mask = cv2.morphologyEx(wood_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    wood_mask = cv2.morphologyEx(wood_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    cnts, _ = cv2.findContours(wood_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_uv = None
    best_dist = 130.0  # max search radius in pixels around expected held-top location
    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        if area < 500.0 or area > 6000.0:
            continue
        M = cv2.moments(cnt)
        if M["m00"] < 1e-6:
            continue
        u = float(M["m10"] / M["m00"])
        v = float(M["m01"] / M["m00"])
        d_exp = float(np.hypot(u - u_exp, v - v_exp))
        d_base = float(np.hypot(u - u_b1, v - v_b1))
        # Must be clearly closer to the elevated held-block projection than to the lower base block
        if d_exp < best_dist and d_exp < d_base and d_base > 30.0:
            best_dist = d_exp
            best_uv = (u, v)

    if best_uv is None:
        return None

    u_h, v_h = best_uv
    d_world = R_mat.T @ (K_inv @ np.array([u_h, v_h, 1.0], dtype=np.float64))
    lam = (z_held_top_cm - cam_pos[2]) / d_world[2]
    p_held = (cam_pos + lam * d_world)[:2]

    if save_debug_path is not None:
        vis = bgr.copy()
        draw_board_grid(vis, calib, calib.homography())
        p0_img, _ = cv2.projectPoints(np.array([[bx, by, 0.0]]), rvec, tvec, K_mat, None)
        cv2.line(
            vis,
            (int(round(p0_img.ravel()[0])), int(round(p0_img.ravel()[1]))),
            (int(round(u_exp)), int(round(v_exp))),
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.circle(vis, (int(round(u_exp)), int(round(v_exp))), 7, (255, 0, 255), -1)
        cv2.circle(vis, (int(round(u_h)), int(round(v_h))), 6, (0, 165, 255), -1)
        err_x = float(p_held[0] - bx)
        err_y = float(p_held[1] - by)
        cv2.putText(
            vis,
            f"Held-Base err: dX={err_x:+.2f}cm, dY={err_y:+.2f}cm",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        save_debug_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_debug_path), vis)

    return float(p_held[0]), float(p_held[1])


# Backward-compatible convenience wrapper
def detect_jengas_on_30cm_board(
    bgr: np.ndarray,
    board_size_cm: float = 30.0,
    cam_height_cm: float = 64.0,
    jenga_height_cm: float = 7.5,
    base_offset_x_cm: float = 2.0,
    base_offset_y_cm: float = 0.0,
    rotate_180: bool = True,
    calib_path: Path = DEFAULT_CALIB_PATH,
    save_debug_path: Optional[Path] = None,
) -> Tuple[List[DetectedRealJenga], np.ndarray]:
    if calib_path.exists():
        calib = BoardCalibration.load(calib_path)
        calib.cam_height_cm = cam_height_cm
        calib.base_offset_x_cm = base_offset_x_cm
        calib.base_offset_y_cm = base_offset_y_cm
    else:
        oriented = cv2.rotate(bgr, cv2.ROTATE_180) if rotate_180 else bgr
        corners = auto_detect_board_corners(oriented)
        calib = BoardCalibration(
            corners_px=corners,
            image_size=(oriented.shape[1], oriented.shape[0]),
            board_size_cm=board_size_cm,
            cam_height_cm=cam_height_cm,
            jenga_height_cm=jenga_height_cm,
            base_offset_x_cm=base_offset_x_cm,
            base_offset_y_cm=base_offset_y_cm,
            rotate_180=rotate_180,
        )
    return detect_jengas_with_calib(bgr, calib, save_debug_path=save_debug_path)

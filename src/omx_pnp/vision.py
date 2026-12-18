"""Eye-in-Hand monocular RGB vision pipeline for standing Jenga localization.

Supports both:
  1) MuJoCoWristCamera  (simulated RGB webcam mounted on OMX link5)
  2) OpenCVWebcamCamera (physical USB RGB webcam via cv2.VideoCapture)

Uses pure monocular RGB image processing (OpenCV HSV top-marker segmentation or
ArUco marker detection) + known plane height (z = JENGA_HEIGHT) + robot FK
Hand-Eye extrinsics to estimate 3D world positions with NO ground-truth cheating.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import mujoco
import numpy as np

from .config import JENGA_HEIGHT, WRIST_CAM_NAME
from .kinematics import OMXKinematics


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class DetectedJenga:
    """Detected standing Jenga block estimated strictly from monocular RGB."""

    pixel_uv: Tuple[float, float]
    world_top_pos: np.ndarray   # (x, y, z_top) on top face plane
    world_center_pos: np.ndarray  # (x, y, z_top - JENGA_HEIGHT/2)
    area_px: float
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in image coordinates


class CameraInterface(ABC):
    """Abstract RGB camera interface shared by MuJoCo simulation and real USB webcam."""

    @abstractmethod
    def get_rgb_frame(self) -> np.ndarray:
        """Capture an HxWx3 uint8 RGB image."""

    @abstractmethod
    def get_intrinsics(self) -> CameraIntrinsics:
        """Return pinhole camera intrinsics."""


class MuJoCoWristCamera(CameraInterface):
    """Simulated Eye-in-Hand RGB webcam rendered from MuJoCo `wrist_cam`."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        camera_name: str = WRIST_CAM_NAME,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.model = model
        self.data = data
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self._cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self._cam_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found in MuJoCo model")
        self._renderer = mujoco.Renderer(model, height=height, width=width)

    def get_rgb_frame(self) -> np.ndarray:
        self._renderer.update_scene(self.data, camera=self.camera_name)
        return self._renderer.render().copy()

    def get_intrinsics(self) -> CameraIntrinsics:
        fovy_rad = np.deg2rad(float(self.model.cam_fovy[self._cam_id]))
        fy = (self.height / 2.0) / np.tan(fovy_rad / 2.0)
        fx = fy
        return CameraIntrinsics(
            fx=float(fx),
            fy=float(fy),
            cx=self.width / 2.0,
            cy=self.height / 2.0,
            width=self.width,
            height=self.height,
        )

    def close(self) -> None:
        self._renderer.close()


class OpenCVWebcamCamera(CameraInterface):
    """Physical USB RGB webcam adapter using OpenCV VideoCapture (for Sim-to-Real)."""

    def __init__(
        self,
        device_index: int = 0,
        intrinsics: Optional[CameraIntrinsics] = None,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self._cap = cv2.VideoCapture(device_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open USB webcam at index {device_index}")
        if intrinsics is None:
            # Default rough 60 deg fovy estimate; replace with cv2.calibrateCamera result on real hardware
            fy = (height / 2.0) / np.tan(np.deg2rad(30.0))
            intrinsics = CameraIntrinsics(fx=float(fy), fy=float(fy), cx=width / 2.0, cy=height / 2.0, width=width, height=height)
        self._intrinsics = intrinsics

    def get_rgb_frame(self) -> np.ndarray:
        ok, bgr = self._cap.read()
        if not ok:
            raise RuntimeError("Failed to read frame from USB webcam")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def get_intrinsics(self) -> CameraIntrinsics:
        return self._intrinsics

    def close(self) -> None:
        self._cap.release()


def pixel_to_world_on_plane(
    u: float,
    v: float,
    intrinsics: CameraIntrinsics,
    cam_pos: np.ndarray,
    cam_rot: np.ndarray,
    plane_z: float,
) -> np.ndarray:
    """Back-project pixel (u, v) through pinhole camera onto horizontal plane z = plane_z.

    cam_rot follows MuJoCo camera frame: +X right, +Y up, -Z optical forward axis.
    """
    # Ray direction in MuJoCo camera frame
    x_norm = (u - intrinsics.cx) / intrinsics.fx
    y_norm = -(v - intrinsics.cy) / intrinsics.fy  # image v points down, camera +Y points up
    ray_cam = np.array([x_norm, y_norm, -1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)

    ray_world = cam_rot @ ray_cam
    if abs(ray_world[2]) < 1e-6:
        raise RuntimeError("Camera ray is parallel to target horizontal plane")

    t = (plane_z - cam_pos[2]) / ray_world[2]
    if t <= 0.0:
        raise RuntimeError(f"Plane z={plane_z} is behind the camera (t={t:.3f})")

    return cam_pos + t * ray_world


class JengaRGBDetector:
    """Detects standing Jenga top-face markers in monocular RGB and projects to 3D world."""

    def __init__(
        self,
        kinematics: OMXKinematics,
        camera_name: str = WRIST_CAM_NAME,
        jenga_height: float = JENGA_HEIGHT,
        min_area_px: float = 80.0,
    ) -> None:
        self.kin = kinematics
        self.camera_name = camera_name
        self.jenga_height = jenga_height
        self.min_area_px = min_area_px

    def detect_from_rgb(
        self,
        rgb: np.ndarray,
        intrinsics: CameraIntrinsics,
        q_arm: np.ndarray,
        mode: str = "wood_top_black",
        aruco_dict_id: int = cv2.aruco.DICT_4X4_50,
    ) -> Tuple[List[DetectedJenga], np.ndarray]:
        """Detect standing Jenga blocks from an RGB frame + current arm joint angles.

        Supported modes:
          - "wood_top_black": Real-world Jenga with black-painted long vertical sides and
                              natural wood top/bottom end faces (verifies black-side
                              adjacency + rectangularity to reject background clutter).
          - "black_top_wood": Reverse pattern (black top end + natural wood sides).
          - "color":          Magenta/crimson top tape marker segmentation.
          - "aruco":          OpenCV ArUco marker detection on top face.

        Returns:
            (detections, annotated_rgb)
        """
        cam_pos, cam_rot = self.kin.camera_pose(q_arm, camera_name=self.camera_name)
        annotated = rgb.copy()
        detections: List[DetectedJenga] = []

        if mode == "aruco":
            aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_id)
            detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            corners, ids, _ = detector.detectMarkers(gray)
            if ids is not None:
                for pts in corners:
                    c_xy = pts[0].mean(axis=0)
                    u, v = float(c_xy[0]), float(c_xy[1])
                    x, y, w, h = cv2.boundingRect(pts[0].astype(np.int32))
                    area = float(cv2.contourArea(pts[0].astype(np.float32)))
                    top_pos = pixel_to_world_on_plane(u, v, intrinsics, cam_pos, cam_rot, self.jenga_height)
                    center_pos = top_pos - np.array([0.0, 0.0, self.jenga_height * 0.5])
                    detections.append(
                        DetectedJenga(
                            pixel_uv=(u, v),
                            world_top_pos=top_pos,
                            world_center_pos=center_pos,
                            area_px=area,
                            bbox=(x, y, w, h),
                        )
                    )
        elif mode in ("wood_top_black", "black_top_wood"):
            # Segment natural wood (handles bright overhead lighting on pine/birch) and black-painted faces in HSV
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            black_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, 75]))
            wood_mask = cv2.inRange(hsv, np.array([8, 22, 80]), np.array([38, 255, 255]))

            top_mask = wood_mask if mode == "wood_top_black" else black_mask
            side_mask = black_mask if mode == "wood_top_black" else wood_mask

            kernel = np.ones((3, 3), np.uint8)
            top_mask = cv2.morphologyEx(top_mask, cv2.MORPH_OPEN, kernel)
            top_mask = cv2.morphologyEx(top_mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(top_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ring_kernel = np.ones((9, 9), np.uint8)
            h_img, w_img = top_mask.shape

            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < 150.0 or area > 4500.0:
                    continue

                # Check rectangularity & aspect ratio of the 25x15 mm top cross-section
                rect = cv2.minAreaRect(cnt)
                rw, rh = rect[1]
                if rw < 5.0 or rh < 5.0:
                    continue
                rect_area = rw * rh
                if (area / rect_area) < 0.62:
                    continue
                aspect = max(rw, rh) / min(rw, rh)
                if aspect > 3.2:
                    continue

                # Side-adjacency check: genuine Jenga top face MUST touch its contrasting side walls
                x, y, w, h = cv2.boundingRect(cnt)
                pad = 8
                x0, y0 = max(0, x - pad), max(0, y - pad)
                x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
                local_cnt = cnt - np.array([[[x0, y0]]], dtype=cnt.dtype)
                roi_top = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                cv2.drawContours(roi_top, [local_cnt], -1, 255, thickness=-1)
                ring = cv2.subtract(cv2.dilate(roi_top, ring_kernel), roi_top)
                ring_px = int(np.count_nonzero(ring))
                if ring_px == 0:
                    continue
                roi_side = side_mask[y0:y1, x0:x1]
                side_touch = int(np.count_nonzero(cv2.bitwise_and(ring, roi_side)))
                if (side_touch / ring_px) < 0.12:
                    continue

                M = cv2.moments(cnt)
                if M["m00"] < 1e-6:
                    continue
                u = float(M["m10"] / M["m00"])
                v = float(M["m01"] / M["m00"])

                top_pos = pixel_to_world_on_plane(u, v, intrinsics, cam_pos, cam_rot, self.jenga_height)
                center_pos = top_pos - np.array([0.0, 0.0, self.jenga_height * 0.5])
                detections.append(
                    DetectedJenga(
                        pixel_uv=(u, v),
                        world_top_pos=top_pos,
                        world_center_pos=center_pos,
                        area_px=area,
                        bbox=(x, y, w, h),
                    )
                )
        else:
            # Segment high-contrast magenta/crimson top marker tape on standing Jenga blocks (disjoint from wood)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            mask = cv2.inRange(hsv, np.array([150, 110, 90]), np.array([179, 255, 255]))

            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < self.min_area_px:
                    continue
                M = cv2.moments(cnt)
                if M["m00"] < 1e-6:
                    continue
                u = float(M["m10"] / M["m00"])
                v = float(M["m01"] / M["m00"])
                x, y, w, h = cv2.boundingRect(cnt)

                top_pos = pixel_to_world_on_plane(u, v, intrinsics, cam_pos, cam_rot, self.jenga_height)
                center_pos = top_pos - np.array([0.0, 0.0, self.jenga_height * 0.5])
                detections.append(
                    DetectedJenga(
                        pixel_uv=(u, v),
                        world_top_pos=top_pos,
                        world_center_pos=center_pos,
                        area_px=area,
                        bbox=(x, y, w, h),
                    )
                )

        # Sort deterministically from right-to-left in workspace (ascending world Y)
        detections.sort(key=lambda d: d.world_center_pos[1])

        # Draw clean visual overlay on annotated RGB frame
        for idx, det in enumerate(detections, start=1):
            x, y, w, h = det.bbox
            u, v = int(round(det.pixel_uv[0])), int(round(det.pixel_uv[1]))
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (40, 230, 90), 2)
            cv2.circle(annotated, (u, v), 4, (255, 255, 0), -1)
            label = f"#{idx} ({det.world_center_pos[0]*100:.1f},{det.world_center_pos[1]*100:.1f})cm"
            cv2.putText(
                annotated,
                label,
                (max(4, x - 30), max(16, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (40, 255, 110),
                1,
                cv2.LINE_AA,
            )

        return detections, annotated

    @staticmethod
    def save_annotated(annotated_rgb: np.ndarray, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), bgr)

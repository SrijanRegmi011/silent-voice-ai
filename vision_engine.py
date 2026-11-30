"""
Silent Voice AI (scilent voice ai) — 3D Spatial Edge Computer Vision Pipeline.

Upgraded to MediaPipe Tasks (`mediapipe.tasks.python.vision`):
- `FaceLandmarker` with `output_face_blendshapes=True` (52 facial muscle scores)
  and `output_facial_transformation_matrixes=True` (3D head pose).
- `PoseLandmarker` using `pose_world_landmarks` in real-world 3D meters (`x, y, z`)
  across 7 upper & lower anatomical zones (`HEAD_CRANIAL`, `LEFT_SHOULDER`,
  `RIGHT_SHOULDER`, `CHEST_THORACIC`, `ABDOMEN`, `LEFT_LOWER_LIMB`,
  `RIGHT_LOWER_LIMB`) with eye-rubbing rejection and 3D limb velocity variance.
- Auto-downloads `face_landmarker.task` and `pose_landmarker_lite.task` once if
  absent locally, then runs 100% offline.
- Immediately discards raw BGR/RGB video frames for strict HIPAA/privacy compliance.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import queue
import socket
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import websockets

DEFAULT_WS_URL = "ws://localhost:8000/ws/edge"
DEFAULT_BED_ID = "ICU-BED-04"
TARGET_FPS = 28.0
CALIBRATION_DURATION_SEC = 5.0
RECONNECT_DELAY_SEC = 2.0

MODEL_DIR = Path(__file__).resolve().parent
FACE_TASK_FILENAME = "face_landmarker.task"
POSE_TASK_FILENAME = "pose_landmarker_lite.task"

FACE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# 60 representative canonical MediaPipe FaceMesh indices (symmetric privacy wireframe)
SAMPLED_FACE_INDICES: Tuple[int, ...] = (
    # Face contour / jawline (16)
    10, 338, 297, 284, 389, 454, 361, 397,
    152, 172, 132, 234, 162, 54, 67, 109,
    # Left eyebrow (5)
    70, 63, 105, 66, 55,
    # Right eyebrow (5)
    300, 293, 334, 296, 285,
    # Left eye (6)
    33, 160, 159, 133, 145, 144,
    # Right eye (6)
    362, 385, 386, 263, 374, 373,
    # Nose bridge & base (6)
    168, 6, 197, 195, 4, 2,
    # Outer & inner lips (16)
    61, 40, 37, 0, 267, 270, 291, 321,
    314, 17, 84, 181, 78, 13, 308, 14,
)

assert len(SAMPLED_FACE_INDICES) == 60
assert len(set(SAMPLED_FACE_INDICES)) == 60

ANATOMICAL_ZONES: Tuple[str, ...] = (
    "HEAD_CRANIAL",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "CHEST_THORACIC",
    "ABDOMEN",
    "LEFT_LOWER_LIMB",
    "RIGHT_LOWER_LIMB",
)


def _download_if_missing(url: str, dest: Path, timeout_sec: float = 60.0) -> Path:
    """Download a MediaPipe .task model file atomically if not already present locally."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(".task.tmp")
    print(f"[VisionEngine] Downloading model asset once for offline use: {dest.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "SilentVoiceAI/2.0"})
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp_path, dest)
    print(f"[VisionEngine] Saved {dest.name} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")
    return dest


def ensure_task_models(model_dir: Path = MODEL_DIR) -> Tuple[Path, Path]:
    """
    Ensure `face_landmarker.task` and `pose_landmarker_lite.task` exist locally.
    Downloads once from Google's official MediaPipe storage bucket when missing.
    """
    face_path = _download_if_missing(FACE_TASK_URL, model_dir / FACE_TASK_FILENAME)
    pose_path = _download_if_missing(POSE_TASK_URL, model_dir / POSE_TASK_FILENAME)
    return face_path, pose_path


@dataclass
class PersonalBlendshapeBaseline:
    """Neutral resting blendshape offsets captured over 5 seconds of calm baseline."""

    brow_furrow_offset: float = 0.0
    eye_squeeze_offset: float = 0.0
    lip_raise_offset: float = 0.0
    eye_openness_baseline: float = 1.0
    calibrated: bool = False


class CalibrationManager:
    """Collects 5 seconds of neutral resting blendshapes and computes median offsets."""

    def __init__(self, duration_sec: float = CALIBRATION_DURATION_SEC) -> None:
        self.duration_sec = duration_sec
        self.active = False
        self.started_at: float = 0.0
        self._samples: List[Dict[str, float]] = []

    def start(self) -> None:
        """Begin a fresh 5-second resting blendshape calibration."""
        self.active = True
        self.started_at = time.monotonic()
        self._samples.clear()

    def remaining_seconds(self) -> float:
        """Return remaining seconds in the active calibration window."""
        if not self.active:
            return 0.0
        return max(0.0, self.duration_sec - (time.monotonic() - self.started_at))

    def add_sample(
        self,
        raw_aus: Dict[str, float],
        baseline: PersonalBlendshapeBaseline,
    ) -> bool:
        """
        Append a valid resting sample during active calibration.
        Returns True on the frame where calibration finishes and updates `baseline`.
        """
        if not self.active:
            return False

        self._samples.append(raw_aus)
        if (time.monotonic() - self.started_at) < self.duration_sec:
            return False

        self.active = False
        if len(self._samples) >= 5:
            baseline.brow_furrow_offset = float(
                np.median([s["raw_brow_furrow"] for s in self._samples])
            )
            baseline.eye_squeeze_offset = float(
                np.median([s["raw_eye_squeeze"] for s in self._samples])
            )
            baseline.lip_raise_offset = float(
                np.median([s["raw_lip_raise"] for s in self._samples])
            )
            baseline.eye_openness_baseline = float(
                max(0.4, np.median([s["raw_eye_openness"] for s in self._samples]))
            )
            baseline.calibrated = True
        self._samples.clear()
        return True


def _clip01(value: float) -> float:
    """Clamp a float strictly to [0.0, 1.0]."""
    return float(max(0.0, min(1.0, value)))


def _dist_3d_coords(p_a: Tuple[float, float, float], p_b: Tuple[float, float, float]) -> float:
    """Compute true 3D Euclidean distance in meters: sqrt(dx^2 + dy^2 + dz^2)."""
    dx = p_a[0] - p_b[0]
    dy = p_a[1] - p_b[1]
    dz = p_a[2] - p_b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _extract_head_pose_deg(matrix: Optional[np.ndarray]) -> Dict[str, float]:
    """Extract approximate pitch, yaw, roll (degrees) from 4x4 facial transformation matrix."""
    if matrix is None:
        return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape[0] < 3 or mat.shape[1] < 3:
        return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
    r = mat[:3, :3]
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    if sy > 1e-6:
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    else:
        pitch = math.degrees(math.atan2(-r[1, 2], r[1, 1]))
        yaw = math.degrees(math.atan2(-r[2, 0], sy))
        roll = 0.0
    return {
        "pitch": round(pitch, 2),
        "yaw": round(yaw, 2),
        "roll": round(roll, 2),
    }


def extract_blendshape_action_units(
    face_result: Any,
    baseline: PersonalBlendshapeBaseline,
) -> Tuple[Dict[str, float], Dict[str, float], List[List[float]], Dict[str, float]]:
    """
    Extract 52-blendshape facial muscle scores (0.0-1.0), head transformation angles,
    and 60 sampled facial [x, y] wireframe coordinates.

    Returns:
        (action_units, raw_calibration_metrics, wireframe_60_xy, head_pose_deg)
    """
    has_face = bool(
        face_result is not None
        and getattr(face_result, "face_landmarks", None)
        and len(face_result.face_landmarks) > 0
    )
    if not has_face:
        return (
            {
                "brow_furrow": 0.0,
                "eye_squeeze": 0.0,
                "eye_openness": 1.0,
                "lip_raise": 0.0,
                "jaw_open": 0.0,
                "mouth_open_ratio": 0.0,
            },
            {
                "raw_brow_furrow": 0.0,
                "raw_eye_squeeze": 0.0,
                "raw_lip_raise": 0.0,
                "raw_eye_openness": 1.0,
            },
            [],
            {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        )

    blendshape_map: Dict[str, float] = {}
    if getattr(face_result, "face_blendshapes", None) and len(face_result.face_blendshapes) > 0:
        for cat in face_result.face_blendshapes[0]:
            blendshape_map[str(cat.category_name)] = float(cat.score)

    def bs(name: str) -> float:
        return blendshape_map.get(name, 0.0)

    # AU4: Brow lowering & inner brow tension
    raw_brow_furrow = _clip01(
        (0.40 * bs("browDownLeft"))
        + (0.40 * bs("browDownRight"))
        + (0.25 * bs("browInnerUp"))
    )

    # AU6/7: Orbit tightening + cheek raise
    raw_eye_squeeze = _clip01(
        (0.30 * bs("eyeSquintLeft"))
        + (0.30 * bs("eyeSquintRight"))
        + (0.25 * bs("cheekSquintLeft"))
        + (0.25 * bs("cheekSquintRight"))
    )

    # AU9/10: Nose wrinkling / upper lip elevation
    raw_lip_raise = _clip01(
        (0.35 * bs("noseSneerLeft"))
        + (0.35 * bs("noseSneerRight"))
        + (0.20 * bs("mouthUpperUpLeft"))
        + (0.20 * bs("mouthUpperUpRight"))
    )

    # Eye openness from blink vs wide-eye blendshapes
    blink_avg = 0.5 * (bs("eyeBlinkLeft") + bs("eyeBlinkRight"))
    wide_avg = 0.5 * (bs("eyeWideLeft") + bs("eyeWideRight"))
    raw_eye_openness = float(max(0.0, min(2.0, 1.0 - blink_avg + wide_avg)))

    jaw_open = _clip01(bs("jawOpen"))

    # Subtract neutral resting personal calibration offsets
    brow_furrow = _clip01(
        (raw_brow_furrow - baseline.brow_furrow_offset)
        / max(1.0 - baseline.brow_furrow_offset, 0.25)
    )
    eye_squeeze = _clip01(
        (raw_eye_squeeze - baseline.eye_squeeze_offset)
        / max(1.0 - baseline.eye_squeeze_offset, 0.25)
    )
    lip_raise = _clip01(
        (raw_lip_raise - baseline.lip_raise_offset)
        / max(1.0 - baseline.lip_raise_offset, 0.25)
    )
    eye_openness = float(
        max(0.0, min(2.0, raw_eye_openness / max(baseline.eye_openness_baseline, 0.3)))
    )

    # False-positive suppression: talking/yawning when jawOpen > 0.45
    if jaw_open > 0.45:
        excess_jaw = _clip01((jaw_open - 0.45) / 0.55)
        lip_raise = _clip01((lip_raise - (0.60 * excess_jaw)) * (1.0 - 0.45 * excess_jaw))
        brow_furrow = _clip01(brow_furrow * (1.0 - 0.30 * excess_jaw))
        eye_squeeze = _clip01(eye_squeeze * (1.0 - 0.30 * excess_jaw))

    lms = face_result.face_landmarks[0]
    wireframe = [
        [round(float(lms[idx].x), 4), round(float(lms[idx].y), 4)]
        for idx in SAMPLED_FACE_INDICES
        if idx < len(lms)
    ]

    matrices = getattr(face_result, "facial_transformation_matrixes", None)
    head_pose_deg = _extract_head_pose_deg(
        matrices[0] if matrices and len(matrices) > 0 else None
    )

    action_units = {
        "brow_furrow": round(brow_furrow, 4),
        "eye_squeeze": round(eye_squeeze, 4),
        "eye_openness": round(eye_openness, 4),
        "lip_raise": round(lip_raise, 4),
        "jaw_open": round(jaw_open, 4),
        "mouth_open_ratio": round(jaw_open, 4),
    }
    raw_metrics = {
        "raw_brow_furrow": raw_brow_furrow,
        "raw_eye_squeeze": raw_eye_squeeze,
        "raw_lip_raise": raw_lip_raise,
        "raw_eye_openness": raw_eye_openness,
    }
    return action_units, raw_metrics, wireframe, head_pose_deg


class PoseWorld3DTracker:
    """
    Computes 3D world-coordinate (meters) protective guarding across 7 anatomical zones,
    eye-rubbing rejection within 0.10m of HEAD_CRANIAL, and 3D limb velocity variance
    across upper and lower extremities.
    """

    def __init__(self) -> None:
        self._prev_joints_m: Optional[Dict[int, Tuple[float, float, float]]] = None
        self._prev_time: Optional[float] = None

    @staticmethod
    def _pt3(lm: Any) -> Tuple[float, float, float]:
        return (float(lm.x), float(lm.y), float(lm.z))

    @staticmethod
    def _visible(lm: Any, threshold: float = 0.35) -> bool:
        vis = float(getattr(lm, "visibility", 1.0))
        pres = float(getattr(lm, "presence", 1.0))
        return vis >= threshold and pres >= threshold

    def process(
        self,
        pose_result: Any,
        now_mono: float,
        brow_furrow: float = 0.0,
        lip_raise: float = 0.0,
    ) -> Dict[str, Any]:
        """Extract 3D guarding zone, distances (m), velocities (m/s), and limb asymmetry."""
        empty_zones = {z: 0.0 for z in ANATOMICAL_ZONES}
        empty_dists: Dict[str, Optional[float]] = {z: None for z in ANATOMICAL_ZONES}
        default_result: Dict[str, Any] = {
            "pose_detected": False,
            "body_agitation": 0.0,
            "guarded_zone": "NONE",
            "zone_confidence": 0.0,
            "guarding_lateral_bias": 0.0,
            "guarding_note": "No pose landmarks detected",
            "limb_asymmetry": 0.0,
            "avoided_side": "NONE",
            "visible_pose_landmarks": 0,
            "shoulder_width_m": 0.0,
            "torso_tilt_deg": 0.0,
            "left_wrist_velocity": 0.0,
            "right_wrist_velocity": 0.0,
            "left_leg_velocity": 0.0,
            "right_leg_velocity": 0.0,
            "head_velocity": 0.0,
            "torso_velocity": 0.0,
            "limb_velocity_variance": 0.0,
            "zone_scores": dict(empty_zones),
            "zone_distances": dict(empty_dists),
            "pose_keypoints": {},
        }

        has_world = bool(
            pose_result is not None
            and getattr(pose_result, "pose_world_landmarks", None)
            and len(pose_result.pose_world_landmarks) > 0
        )
        if not has_world:
            self._prev_joints_m = None
            self._prev_time = None
            return default_result

        world_lms = pose_result.pose_world_landmarks[0]
        norm_lms = (
            pose_result.pose_landmarks[0]
            if getattr(pose_result, "pose_landmarks", None)
            and len(pose_result.pose_landmarks) > 0
            else None
        )

        vis_source = norm_lms if norm_lms is not None else world_lms
        visible_count = sum(1 for lm in vis_source if self._visible(lm, 0.35))

        keypoint_map = {
            "nose": 0,
            "left_shoulder": 11,
            "right_shoulder": 12,
            "left_elbow": 13,
            "right_elbow": 14,
            "left_wrist": 15,
            "right_wrist": 16,
            "left_hip": 23,
            "right_hip": 24,
            "left_knee": 25,
            "right_knee": 26,
            "left_ankle": 27,
            "right_ankle": 28,
        }
        pose_keypoints: Dict[str, List[float]] = {}
        if norm_lms is not None:
            pose_keypoints = {
                name: [round(float(norm_lms[idx].x), 4), round(float(norm_lms[idx].y), 4)]
                for name, idx in keypoint_map.items()
                if idx < len(norm_lms) and self._visible(norm_lms[idx], 0.35)
            }

        if not (
            self._visible(vis_source[11], 0.30) and self._visible(vis_source[12], 0.30)
        ):
            default_result["pose_detected"] = True
            default_result["visible_pose_landmarks"] = visible_count
            default_result["pose_keypoints"] = pose_keypoints
            return default_result

        nose = self._pt3(world_lms[0])
        l_shoulder = self._pt3(world_lms[11])
        r_shoulder = self._pt3(world_lms[12])
        shoulder_width_m = _dist_3d_coords(l_shoulder, r_shoulder)
        shoulder_mid = (
            0.5 * (l_shoulder[0] + r_shoulder[0]),
            0.5 * (l_shoulder[1] + r_shoulder[1]),
            0.5 * (l_shoulder[2] + r_shoulder[2]),
        )

        # Shoulder roll tilt angle in degrees
        torso_tilt_deg = math.degrees(
            math.atan2(
                l_shoulder[1] - r_shoulder[1],
                abs(l_shoulder[0] - r_shoulder[0]) + 1e-5,
            )
        )

        # In MediaPipe pose_world_landmarks, +y points downward in meters
        chest_thoracic = (
            shoulder_mid[0],
            shoulder_mid[1] + 0.12,
            shoulder_mid[2],
        )

        if self._visible(vis_source[23], 0.35) and self._visible(vis_source[24], 0.35):
            l_hip = self._pt3(world_lms[23])
            r_hip = self._pt3(world_lms[24])
            hip_mid = (
                0.5 * (l_hip[0] + r_hip[0]),
                0.5 * (l_hip[1] + r_hip[1]),
                0.5 * (l_hip[2] + r_hip[2]),
            )
        else:
            hip_mid = (
                shoulder_mid[0],
                shoulder_mid[1] + 0.48,
                shoulder_mid[2],
            )

        abdomen = (
            0.5 * (chest_thoracic[0] + hip_mid[0]),
            0.5 * (chest_thoracic[1] + hip_mid[1]),
            0.5 * (chest_thoracic[2] + hip_mid[2]),
        )

        zones_m: Dict[str, Optional[Tuple[float, float, float]]] = {
            "HEAD_CRANIAL": nose if self._visible(vis_source[0], 0.30) else None,
            "LEFT_SHOULDER": l_shoulder,
            "RIGHT_SHOULDER": r_shoulder,
            "CHEST_THORACIC": chest_thoracic,
            "ABDOMEN": abdomen,
            "LEFT_LOWER_LIMB": (
                self._pt3(world_lms[25]) if self._visible(vis_source[25], 0.35) else None
            ),
            "RIGHT_LOWER_LIMB": (
                self._pt3(world_lms[26]) if self._visible(vis_source[26], 0.35) else None
            ),
        }

        # Real-world 3D guarding radii in meters
        radii_m: Dict[str, float] = {
            "HEAD_CRANIAL": 0.24,
            "LEFT_SHOULDER": 0.22,
            "RIGHT_SHOULDER": 0.22,
            "CHEST_THORACIC": 0.26,
            "ABDOMEN": 0.26,
            "LEFT_LOWER_LIMB": 0.26,
            "RIGHT_LOWER_LIMB": 0.26,
        }

        wrists_m: List[Tuple[str, Tuple[float, float, float]]] = []
        if self._visible(vis_source[15], 0.35):
            wrists_m.append(("LEFT", self._pt3(world_lms[15])))
        if self._visible(vis_source[16], 0.35):
            wrists_m.append(("RIGHT", self._pt3(world_lms[16])))

        best_zone = "NONE"
        best_conf = 0.0
        guarding_lateral_bias = 0.0
        guarding_note = "No active protective guarding"
        zone_scores: Dict[str, float] = dict(empty_zones)
        zone_distances: Dict[str, Optional[float]] = dict(empty_dists)

        # Unit vector from patient's right shoulder (12) toward left shoulder (11)
        lr_vec = (
            l_shoulder[0] - r_shoulder[0],
            l_shoulder[1] - r_shoulder[1],
            l_shoulder[2] - r_shoulder[2],
        )
        lr_norm = max(1e-4, math.sqrt(lr_vec[0] ** 2 + lr_vec[1] ** 2 + lr_vec[2] ** 2))
        lr_unit = (lr_vec[0] / lr_norm, lr_vec[1] / lr_norm, lr_vec[2] / lr_norm)

        for _side, wrist_pos in wrists_m:
            for zone_name, zone_center in zones_m.items():
                if zone_center is None:
                    continue
                dist_m = _dist_3d_coords(wrist_pos, zone_center)
                prev_d = zone_distances[zone_name]
                if prev_d is None or dist_m < prev_d:
                    zone_distances[zone_name] = round(dist_m, 4)

                radius = radii_m[zone_name]
                if dist_m < radius:
                    conf = _clip01(1.0 - (dist_m / radius))
                    conf = float(min(0.99, max(0.15, conf * 1.15)))
                    if conf > zone_scores[zone_name]:
                        zone_scores[zone_name] = round(conf, 4)
                    if conf > best_conf:
                        best_conf = conf
                        best_zone = zone_name
                        rel = (
                            wrist_pos[0] - zone_center[0],
                            wrist_pos[1] - zone_center[1],
                            wrist_pos[2] - zone_center[2],
                        )
                        lat_m = (rel[0] * lr_unit[0]) + (rel[1] * lr_unit[1]) + (rel[2] * lr_unit[2])
                        half_w = max(0.10, 0.5 * shoulder_width_m)
                        guarding_lateral_bias = float(max(-1.0, min(1.0, lat_m / half_w)))

        # Eye-rubbing / casual face-touch rejection (< 0.10m from HEAD_CRANIAL without facial pain)
        head_dist = zone_distances.get("HEAD_CRANIAL")
        if (
            head_dist is not None
            and head_dist <= 0.10
            and brow_furrow < 0.25
            and lip_raise < 0.25
        ):
            best_zone = "NONE"
            best_conf = 0.0
            zone_scores["HEAD_CRANIAL"] = 0.0
            guarding_note = "Normal facial touch / eye rubbing suppressed"
        elif best_zone != "NONE":
            guarding_note = f"3D guarding near {best_zone} ({zone_distances.get(best_zone)}m)"

        # 3D joint velocity variance & upper/lower limb asymmetry (m/s)
        tracked_indices = (0, 11, 12, 15, 16, 25, 26, 27, 28)
        current_joints: Dict[int, Tuple[float, float, float]] = {}
        for idx in tracked_indices:
            if idx < len(world_lms) and self._visible(vis_source[idx], 0.30):
                current_joints[idx] = self._pt3(world_lms[idx])

        body_agitation = 0.0
        limb_asymmetry = 0.0
        avoided_side = "NONE"
        v_left_wrist = 0.0
        v_right_wrist = 0.0
        v_left_leg = 0.0
        v_right_leg = 0.0
        v_head = 0.0
        v_torso = 0.0
        vel_variance = 0.0

        if self._prev_joints_m is not None and self._prev_time is not None:
            dt = max(0.01, min(0.25, now_mono - self._prev_time))
            joint_vels: Dict[int, float] = {}
            for idx, pos in current_joints.items():
                if idx in self._prev_joints_m:
                    vel_mps = _dist_3d_coords(pos, self._prev_joints_m[idx]) / dt
                    joint_vels[idx] = max(0.0, vel_mps - 0.025)

            if joint_vels:
                vel_list = list(joint_vels.values())
                mean_vel = float(np.mean(vel_list))
                vel_variance = float(np.var(vel_list))
                # ~0.75 m/s sustained across body joints maps near 1.0 agitation
                body_agitation = _clip01(mean_vel / 0.75)

            v_head = joint_vels.get(0, 0.0)
            torso_vels = [joint_vels[i] for i in (11, 12) if i in joint_vels]
            if torso_vels:
                v_torso = float(np.mean(torso_vels))

            v_left_wrist = joint_vels.get(15, 0.0)
            v_right_wrist = joint_vels.get(16, 0.0)
            l_leg_vels = [joint_vels[i] for i in (25, 27) if i in joint_vels]
            r_leg_vels = [joint_vels[i] for i in (26, 28) if i in joint_vels]
            v_left_leg = float(np.mean(l_leg_vels)) if l_leg_vels else 0.0
            v_right_leg = float(np.mean(r_leg_vels)) if r_leg_vels else 0.0

            left_activity = max(v_left_wrist, v_left_leg)
            right_activity = max(v_right_wrist, v_right_leg)
            if max(left_activity, right_activity) > 0.12:
                limb_asymmetry = _clip01(
                    abs(left_activity - right_activity)
                    / (left_activity + right_activity + 1e-5)
                )
                if limb_asymmetry >= 0.35:
                    avoided_side = "LEFT" if left_activity < right_activity else "RIGHT"

        self._prev_joints_m = current_joints
        self._prev_time = now_mono

        return {
            "pose_detected": True,
            "body_agitation": round(body_agitation, 4),
            "guarded_zone": best_zone,
            "zone_confidence": round(best_conf, 4),
            "guarding_lateral_bias": round(guarding_lateral_bias, 4),
            "guarding_note": guarding_note,
            "limb_asymmetry": round(limb_asymmetry, 4),
            "avoided_side": avoided_side,
            "visible_pose_landmarks": visible_count,
            "shoulder_width_m": round(shoulder_width_m, 4),
            "torso_tilt_deg": round(torso_tilt_deg, 2),
            "left_wrist_velocity": round(v_left_wrist, 4),
            "right_wrist_velocity": round(v_right_wrist, 4),
            "left_leg_velocity": round(v_left_leg, 4),
            "right_leg_velocity": round(v_right_leg, 4),
            "head_velocity": round(v_head, 4),
            "torso_velocity": round(v_torso, 4),
            "limb_velocity_variance": round(vel_variance, 4),
            "zone_scores": zone_scores,
            "zone_distances": zone_distances,
            "pose_keypoints": pose_keypoints,
        }


class WebSocketEdgeStreamer:
    """Background asyncio thread streaming 3D telemetry JSON and receiving CALIBRATE commands."""

    def __init__(self, ws_url: str, calibrate_event: threading.Event) -> None:
        self.ws_url = ws_url
        self.calibrate_event = calibrate_event
        self._outgoing: queue.Queue[str] = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()
        self.connected = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Launch the background WebSocket client thread."""
        self._thread = threading.Thread(
            target=self._run_loop, name="ws-edge-streamer", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the background WebSocket thread to stop cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def enqueue(self, payload: Dict[str, Any]) -> None:
        """Push latest telemetry packet without blocking; drop oldest if queue is full."""
        encoded = json.dumps(payload, separators=(",", ":"))
        if self._outgoing.full():
            try:
                self._outgoing.get_nowait()
            except queue.Empty:
                pass
        try:
            self._outgoing.put_nowait(encoded)
        except queue.Full:
            pass

    def _run_loop(self) -> None:
        asyncio.run(self._ws_lifecycle())

    async def _ws_lifecycle(self) -> None:
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=10,
                    ping_timeout=10,
                    close_timeout=2,
                ) as ws:
                    self.connected = True
                    sender = asyncio.create_task(self._sender(ws))
                    receiver = asyncio.create_task(self._receiver(ws))
                    done, pending = await asyncio.wait(
                        {sender, receiver},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    for task in done:
                        _ = task.exception()
            except Exception:
                self.connected = False
                await asyncio.sleep(1.5)
            finally:
                self.connected = False

    async def _sender(self, ws: Any) -> None:
        while not self._stop_event.is_set():
            try:
                msg = self._outgoing.get_nowait()
                await ws.send(msg)
            except queue.Empty:
                await asyncio.sleep(0.01)

    async def _receiver(self, ws: Any) -> None:
        async for raw_msg in ws:
            if self._stop_event.is_set():
                break
            cmd = ""
            if isinstance(raw_msg, bytes):
                raw_msg = raw_msg.decode("utf-8", errors="ignore")
            text = str(raw_msg).strip()
            if text.upper() == "CALIBRATE":
                cmd = "CALIBRATE"
            else:
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        cmd = str(parsed.get("command", "")).strip().upper()
                except json.JSONDecodeError:
                    cmd = ""
            if cmd == "CALIBRATE":
                self.calibrate_event.set()


def parse_camera_source(raw_input: str) -> Union[int, str]:
    """
    Parse user camera input:
    - empty -> 0 (default laptop webcam)
    - digits -> int webcam index
    - bare IP/host:port without scheme (e.g. 192.168.43.1:8080) -> prepend http://
    - bare IP without port (e.g. 192.168.43.1) -> http://192.168.43.1:8080
    """
    cleaned = raw_input.strip().strip('"').strip("'")
    if not cleaned:
        return 0
    if cleaned.isdigit():
        return int(cleaned)
    if "://" not in cleaned and (":" in cleaned or cleaned.count(".") >= 3):
        cleaned = f"http://{cleaned}"
    if cleaned.startswith("http"):
        parsed = urllib.parse.urlparse(cleaned)
        if parsed.hostname and parsed.port is None and parsed.path in ("", "/"):
            return f"{parsed.scheme}://{parsed.hostname}:8080"
    return cleaned


def _tcp_reachable(url: str, timeout_sec: float = 2.0) -> bool:
    """Fast TCP reachability check so unreachable hotspot IPs fail quickly instead of hanging FFmpeg."""
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname
    if not host:
        return True
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout_sec):
            return True
    except OSError:
        return False


class HttpMjpegCapture:
    """
    Pure-Python HTTP MJPEG / JPEG-snapshot fallback capture for Mobile IP Webcam.
    Used automatically when OpenCV's FFmpeg backend fails to open/decode an IP Webcam stream.
    """

    def __init__(self, url: str, snapshot_mode: bool = False, timeout_sec: float = 4.0) -> None:
        self.url = url
        self.snapshot_mode = snapshot_mode
        self.timeout_sec = timeout_sec
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_event = threading.Event()
        self._opened = True
        self._resp: Any = None
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        try:
            if self.snapshot_mode:
                while not self._stop_event.is_set():
                    req = urllib.request.Request(self.url, headers={"User-Agent": "SilentVoiceAI/1.0"})
                    with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                        data = resp.read()
                    arr = np.frombuffer(data, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        with self._lock:
                            self._latest_frame = frame
                        self._frame_event.set()
                    time.sleep(0.03)
            else:
                req = urllib.request.Request(self.url, headers={"User-Agent": "SilentVoiceAI/1.0"})
                self._resp = urllib.request.urlopen(req, timeout=self.timeout_sec)
                buf = bytearray()
                while not self._stop_event.is_set():
                    chunk = self._resp.read(16384)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    start = buf.find(b"\xff\xd8")
                    if start == -1:
                        if len(buf) > 1048576:
                            buf.clear()
                        continue
                    end = buf.find(b"\xff\xd9", start + 2)
                    if end == -1:
                        if start > 0:
                            del buf[:start]
                        continue
                    jpg_bytes = bytes(buf[start : end + 2])
                    del buf[: end + 2]
                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        with self._lock:
                            self._latest_frame = frame
                        self._frame_event.set()
        except Exception:
            pass
        finally:
            self._opened = False
            self._frame_event.set()
            if self._resp is not None:
                try:
                    self._resp.close()
                except Exception:
                    pass

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._frame_event.wait(timeout=3.0):
            return False, None
        with self._lock:
            if self._latest_frame is None:
                return False, None
            frame = self._latest_frame.copy()
        return True, frame

    def release(self) -> None:
        self._stop_event.set()
        self._opened = False
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass


def open_capture_with_low_latency(source: Union[int, str]) -> Optional[Any]:
    """
    Open local webcam or Mobile IP Webcam MJPEG stream with CAP_PROP_BUFFERSIZE=1
    to prevent Wi-Fi frame queuing and latency buildup.
    """
    if isinstance(source, str) and source.startswith("http"):
        if not _tcp_reachable(source, timeout_sec=2.0):
            print(f"[VisionEngine] Cannot reach {source} (TCP timeout/refused).")
            print(
                "[VisionEngine] Tip: Make sure phone and computer are on the same Wi-Fi/hotspot, "
                "IP Webcam server is started, and use the exact IP:8080 shown in the app "
                "(e.g. http://192.168.43.1:8080/video)."
            )
            return None

        parsed = urllib.parse.urlparse(source)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if parsed.path in ("", "/"):
            candidates: List[str] = [
                f"{base}/video",
                f"{base}/videofeed",
                f"{base}/mjpegfeed",
                source,
            ]
        else:
            candidates = [source]
            if f"{base}/video" not in candidates:
                candidates.append(f"{base}/video")
            if f"{base}/videofeed" not in candidates:
                candidates.append(f"{base}/videofeed")

        for candidate in candidates:
            print(f"[VisionEngine] Trying stream (OpenCV): {candidate}")
            cap = cv2.VideoCapture(candidate)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    del frame
                    return cap
            cap.release()

            print(f"[VisionEngine] Trying stream (HTTP MJPEG): {candidate}")
            mjpeg_cap = HttpMjpegCapture(candidate, snapshot_mode=False)
            ok, frame = mjpeg_cap.read()
            if ok and frame is not None:
                del frame
                return mjpeg_cap
            mjpeg_cap.release()

        shot_url = f"{base}/shot.jpg"
        print(f"[VisionEngine] Trying snapshot fallback: {shot_url}")
        shot_cap = HttpMjpegCapture(shot_url, snapshot_mode=True)
        ok, frame = shot_cap.read()
        if ok and frame is not None:
            del frame
            return shot_cap
        shot_cap.release()
        return None

    print(f"[VisionEngine] Trying local camera: {source}")
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if cap.isOpened():
        ok, frame = cap.read()
        if ok and frame is not None:
            del frame
            return cap
    cap.release()
    return None


def render_privacy_hud(
    wireframe: List[List[float]],
    status_lines: List[str],
    calibrating: bool,
    calib_remaining: float,
    width: int = 640,
    height: int = 480,
) -> np.ndarray:
    """
    Render a lightweight black privacy-by-design canvas containing ONLY
    anonymized green facial wireframe dots and 3D telemetry status text.
    """
    canvas = np.zeros((height, width, 3), dtype=np.uint8)

    cv2.putText(
        canvas,
        "SILENT VOICE AI | 3D PRIVACY MESH (RAW VIDEO DISCARDED)",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.49,
        (0, 220, 120),
        1,
        cv2.LINE_AA,
    )

    dot_color = (0, 255, 255) if calibrating else (0, 255, 100)
    for pt in wireframe:
        px = int(max(0, min(width - 1, pt[0] * width)))
        py = int(max(0, min(height - 1, pt[1] * height)))
        cv2.circle(canvas, (px, py), 2, dot_color, -1, lineType=cv2.LINE_AA)

    y_pos = 52
    for line in status_lines:
        cv2.putText(
            canvas,
            line,
            (14, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (200, 240, 210),
            1,
            cv2.LINE_AA,
        )
        y_pos += 22

    if calibrating:
        cv2.putText(
            canvas,
            f"CALIBRATING 52-BLENDSHAPE BASELINE: {calib_remaining:.1f}s (KEEP CALM)",
            (14, height - 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        canvas,
        "[C] 5s Resting Calibration  |  [Q] Quit",
        (14, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (140, 180, 150),
        1,
        cv2.LINE_AA,
    )
    return canvas


def run_vision_pipeline(
    source: Union[int, str],
    ws_url: str = DEFAULT_WS_URL,
    bed_id: str = DEFAULT_BED_ID,
    headless: bool = False,
) -> None:
    """Main 3D offline edge vision loop using MediaPipe Tasks FaceLandmarker & PoseLandmarker."""
    face_model_path, pose_model_path = ensure_task_models(MODEL_DIR)

    face_options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(face_model_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    pose_options = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_options)
    pose_landmarker = mp_vision.PoseLandmarker.create_from_options(pose_options)

    calibrate_event = threading.Event()
    streamer = WebSocketEdgeStreamer(ws_url=ws_url, calibrate_event=calibrate_event)
    streamer.start()

    baseline = PersonalBlendshapeBaseline()
    calibration = CalibrationManager(duration_sec=CALIBRATION_DURATION_SEC)
    pose_tracker = PoseWorld3DTracker()

    window_name = f"Silent Voice AI - 3D Privacy Mesh ({bed_id})"
    cap: Optional[cv2.VideoCapture] = None
    frame_interval = 1.0 / TARGET_FPS
    last_fps_time = time.monotonic()
    last_video_ts_ms = 0
    frame_counter = 0
    measured_fps = 0.0

    print(f"[VisionEngine] Starting 3D Tasks edge pipeline for {bed_id}")
    print(f"[VisionEngine] Camera source: {source} | Backend WS: {ws_url}")

    try:
        while True:
            loop_start = time.monotonic()

            if calibrate_event.is_set():
                calibrate_event.clear()
                calibration.start()
                print("[VisionEngine] 5-second resting blendshape calibration started.")

            if cap is None or not cap.isOpened():
                if not headless:
                    reconn_canvas = render_privacy_hud(
                        wireframe=[],
                        status_lines=[
                            f"Bed: {bed_id}",
                            f"Stream: RECONNECTING to {source}...",
                            f"Backend WS: {'CONNECTED' if streamer.connected else 'WAITING'}",
                        ],
                        calibrating=False,
                        calib_remaining=0.0,
                    )
                    cv2.imshow(window_name, reconn_canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break

                cap = open_capture_with_low_latency(source)
                if cap is None:
                    time.sleep(RECONNECT_DELAY_SEC)
                    continue
                print(f"[VisionEngine] Connected to camera stream: {source}")

            ok, frame = cap.read()
            if not ok or frame is None:
                print("[VisionEngine] Stream interrupted. Reconnecting...")
                cap.release()
                cap = None
                time.sleep(1.0)
                continue

            rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Strictly monotonic millisecond timestamp required by RunningMode.VIDEO
            now_mono = time.monotonic()
            ts_ms = max(last_video_ts_ms + 1, int(now_mono * 1000))
            last_video_ts_ms = ts_ms

            face_result = face_landmarker.detect_for_video(mp_image, ts_ms)
            pose_result = pose_landmarker.detect_for_video(mp_image, ts_ms)

            # HIPAA / Privacy-by-design: immediately discard raw video frames from memory
            del mp_image
            del rgb_frame
            del frame

            action_units, raw_metrics, wireframe, head_pose_deg = (
                extract_blendshape_action_units(face_result, baseline)
            )
            face_detected = len(wireframe) > 0
            if face_detected:
                if calibration.add_sample(raw_metrics, baseline):
                    print(
                        "[VisionEngine] Personal blendshape baseline calibrated:",
                        asdict(baseline),
                    )

            pose_kinematics = pose_tracker.process(
                pose_result=pose_result,
                now_mono=now_mono,
                brow_furrow=action_units["brow_furrow"],
                lip_raise=action_units["lip_raise"],
            )

            payload: Dict[str, Any] = {
                "bed_id": bed_id,
                "timestamp_mono": round(now_mono, 4),
                "face_detected": face_detected,
                "pose_detected": pose_kinematics["pose_detected"],
                "hands_detected_count": 0,
                "calibrated": baseline.calibrated,
                "calibrating": calibration.active,
                "brow_furrow": action_units["brow_furrow"],
                "eye_squeeze": action_units["eye_squeeze"],
                "eye_openness": action_units["eye_openness"],
                "lip_raise": action_units["lip_raise"],
                "jaw_open": action_units["jaw_open"],
                "mouth_open_ratio": action_units["mouth_open_ratio"],
                "head_pose_deg": head_pose_deg,
                "body_agitation": pose_kinematics["body_agitation"],
                "guarded_zone": pose_kinematics["guarded_zone"],
                "zone_confidence": pose_kinematics["zone_confidence"],
                "guarding_lateral_bias": pose_kinematics["guarding_lateral_bias"],
                "guarding_note": pose_kinematics["guarding_note"],
                "limb_asymmetry": pose_kinematics["limb_asymmetry"],
                "avoided_side": pose_kinematics["avoided_side"],
                "visible_pose_landmarks": pose_kinematics["visible_pose_landmarks"],
                "shoulder_width_m": pose_kinematics["shoulder_width_m"],
                "torso_tilt_deg": pose_kinematics["torso_tilt_deg"],
                "left_wrist_velocity": pose_kinematics["left_wrist_velocity"],
                "right_wrist_velocity": pose_kinematics["right_wrist_velocity"],
                "left_leg_velocity": pose_kinematics["left_leg_velocity"],
                "right_leg_velocity": pose_kinematics["right_leg_velocity"],
                "head_velocity": pose_kinematics["head_velocity"],
                "torso_velocity": pose_kinematics["torso_velocity"],
                "limb_velocity_variance": pose_kinematics["limb_velocity_variance"],
                "zone_scores": pose_kinematics["zone_scores"],
                "zone_distances": pose_kinematics["zone_distances"],
                "pose_keypoints": pose_kinematics["pose_keypoints"],
                "landmarks": wireframe,
            }
            streamer.enqueue(payload)

            frame_counter += 1
            if (now_mono - last_fps_time) >= 1.0:
                measured_fps = frame_counter / (now_mono - last_fps_time)
                frame_counter = 0
                last_fps_time = now_mono

            if not headless:
                status_lines = [
                    f"Bed: {bed_id} | FPS: {measured_fps:.1f} | WS: {'LIVE' if streamer.connected else 'RECONNECTING'}",
                    f"Baseline: {'CALIBRATED' if baseline.calibrated else 'DEFAULT (Press C)'} | Face: {'YES' if face_detected else 'NO'} | 3D Pose: {'YES' if pose_kinematics['pose_detected'] else 'NO'}",
                    f"AU4 Brow: {action_units['brow_furrow']:.2f} | AU6/7 EyeSq: {action_units['eye_squeeze']:.2f} | AU9/10 Lip: {action_units['lip_raise']:.2f} | Jaw: {action_units['jaw_open']:.2f}",
                    f"Agitation: {pose_kinematics['body_agitation']:.2f} | Zone: {pose_kinematics['guarded_zone']} ({pose_kinematics['zone_confidence']:.2f})",
                    f"3D Note: {pose_kinematics['guarding_note']}",
                ]
                hud = render_privacy_hud(
                    wireframe=wireframe,
                    status_lines=status_lines,
                    calibrating=calibration.active,
                    calib_remaining=calibration.remaining_seconds(),
                )
                cv2.imshow(window_name, hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("c"):
                    calibration.start()
                    print("[VisionEngine] Manual 5s resting blendshape calibration triggered.")

            elapsed = time.monotonic() - loop_start
            sleep_for = frame_interval - elapsed
            if sleep_for > 0:
                time.sleep(sleep_for)
    except KeyboardInterrupt:
        print("\n[VisionEngine] Shutdown requested.")
    finally:
        streamer.stop()
        if cap is not None:
            cap.release()
        face_landmarker.close()
        pose_landmarker.close()
        if not headless:
            cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Silent Voice AI — 3D Spatial Offline Edge Vision Pipeline"
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Mobile IP Webcam URL (e.g. http://192.168.0.43:8080/video) or webcam index (0).",
    )
    parser.add_argument(
        "--ws-url",
        type=str,
        default=DEFAULT_WS_URL,
        help=f"Backend WebSocket ingest URL (default: {DEFAULT_WS_URL}).",
    )
    parser.add_argument(
        "--bed-id",
        type=str,
        default=DEFAULT_BED_ID,
        help=f"Patient bed identifier (default: {DEFAULT_BED_ID}).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening the local OpenCV black privacy HUD window.",
    )
    args = parser.parse_args()

    if args.source is None:
        try:
            user_in = input(
                "Enter Mobile IP Webcam URL (e.g. http://192.168.0.43:8080/video) "
                "[Press Enter for default webcam 0]: "
            )
        except EOFError:
            user_in = ""
        source = parse_camera_source(user_in)
    else:
        source = parse_camera_source(args.source)

    run_vision_pipeline(
        source=source,
        ws_url=args.ws_url,
        bed_id=args.bed_id,
        headless=args.headless,
    )


if __name__ == "__main__":
    main()

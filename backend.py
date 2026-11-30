"""
Silent Voice AI (scilent voice ai) — 3D Spatial + Offline Agentic LLM Backend.

Runs on 0.0.0.0:8000 for 100% offline local LAN / hotspot connectivity.
Architecture:
1. Real-Time 30 FPS Fast Path:
   - Maintains a 3-second sliding window (`collections.deque(maxlen=75)`) per bed.
   - Scores `pain_score` (0.0-10.0), `distress_type`, `sedation_rass`, and
     7-zone 3D `suspected_location` (`HEAD_CRANIAL`, `LEFT_SHOULDER`,
     `RIGHT_SHOULDER`, `CHEST_THORACIC`, `ABDOMEN`, `LEFT_LOWER_LIMB`,
     `RIGHT_LOWER_LIMB`) synchronously with <10ms latency.
2. Asynchronous Event-Driven LLM Clinical Agent (`http://localhost:11434/api/generate`):
   - When `pain_score >= 6.0` persists continuously for `>= 4.0s`, spawns a
     non-blocking background task querying local Ollama (`llama3.2:3b`, 3.0s timeout)
     with 3D telemetry, guarded anatomical zone, patient surgical history from
     `patient_profiles`, and last analgesic timestamp to produce a 2-sentence
     clinical contextualization for `nurse_recommendation`.
   - `GET /api/shift-report/{bed_id}` also queries local Ollama (`llama3.2:3b`,
     3.0s timeout) to synthesize SQLite logs into a professional EMR handoff note,
     with seamless deterministic offline fallback if Ollama is unavailable.
"""

from __future__ import annotations

import asyncio
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Deque, Dict, List, Optional, Set
import urllib.error
import urllib.request

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

import database

SLIDING_WINDOW_FRAMES = 75  # ~3.0 seconds at ~25 FPS
ALERT_PAIN_THRESHOLD = 6.0
ALERT_PERSISTENCE_SEC = 4.0
LOCALIZATION_PAIN_THRESHOLD = 4.0
TELEMETRY_LOG_INTERVAL_SEC = 1.0
MED_EFFICACY_EVAL_INTERVAL_SEC = 5.0

OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"
OLLAMA_TIMEOUT_SEC = 3.0

ANATOMICAL_ZONES = (
    "HEAD_CRANIAL",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "CHEST_THORACIC",
    "ABDOMEN",
    "LEFT_LOWER_LIMB",
    "RIGHT_LOWER_LIMB",
)


class MedicationRequest(BaseModel):
    """Payload accepted by POST /api/medication."""

    bed_id: str = Field(..., min_length=1, examples=["ICU-BED-04"])
    drug_name: str = Field(..., min_length=1, examples=["Morphine"])
    dosage: str = Field(..., min_length=1, examples=["2 mg IV"])


class CalibrateRequest(BaseModel):
    """Optional payload for POST /api/calibrate."""

    bed_id: Optional[str] = None


def _clip(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _percentile(values: List[float], pct: float) -> float:
    """Compute linear-interpolated percentile without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def _ollama_generate_sync(prompt: str, timeout_sec: float = OLLAMA_TIMEOUT_SEC) -> str:
    """Synchronous HTTP POST to local Ollama /api/generate with strict timeout."""
    payload = json.dumps(
        {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_GENERATE_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    text = str(parsed.get("response", "")).strip()
    if not text:
        raise ValueError("Empty response from Ollama")
    return text


async def query_ollama_safe(prompt: str, timeout_sec: float = OLLAMA_TIMEOUT_SEC) -> Optional[str]:
    """
    Non-blocking query to local Ollama (`llama3.2:3b`) with a mandatory 3.0s
    offline fail-safe timeout. Returns None if Ollama is unreachable or times out.
    """
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_ollama_generate_sync, prompt, timeout_sec),
            timeout=timeout_sec + 0.2,
        )
    except Exception:
        return None


def _format_last_med_elapsed(latest_med: Optional[Dict[str, Any]]) -> str:
    """Format drug, dosage, and elapsed time since last analgesic administration."""
    if latest_med is None:
        return "No analgesic administered yet this session"
    elapsed_str = "recently"
    try:
        med_dt = datetime.fromisoformat(str(latest_med["timestamp"]))
        mins = max(0, int((datetime.now(timezone.utc) - med_dt).total_seconds() // 60))
        hours, rem_mins = divmod(mins, 60)
        elapsed_str = f"{hours}h {rem_mins}m ago" if hours > 0 else f"{rem_mins}m ago"
    except Exception:
        pass
    return (
        f"{latest_med['drug_name']} ({latest_med['dosage']}) "
        f"administered {elapsed_str} at {latest_med['timestamp']}"
    )


class BedClinicalState:
    """Maintains per-bed sliding window, 3D fast-path scoring, and async LLM alert agent."""

    def __init__(self, bed_id: str) -> None:
        self.bed_id = bed_id
        self.window: Deque[Dict[str, Any]] = deque(maxlen=SLIDING_WINDOW_FRAMES)
        self.pain_high_since: Optional[float] = None
        self.alert_active: bool = False
        self.active_alert_id: Optional[int] = None
        self.last_db_log_time: float = time.monotonic()
        self.last_med_eval_time: float = 0.0
        self.sec_accumulator: List[Dict[str, Any]] = []
        self.latest_packet: Optional[Dict[str, Any]] = None

        # Asynchronous LLM contextualization state for active alert episodes
        self.llm_recommendation: Optional[str] = None
        self.llm_recommendation_source: str = "deterministic"
        self.llm_task_inflight: bool = False
        self._llm_queried_alert_id: Optional[int] = None

    def process_frame(self, raw_frame: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fast-path (<10ms) frame ingestion, temporal filtering, 3D scoring,
        alarm-fatigue filtering, and 1-second SQLite snapshot aggregation.
        """
        now_mono = time.monotonic()
        now_iso = database.utc_now_iso()

        raw_zone_scores = raw_frame.get("zone_scores") or {}
        if not isinstance(raw_zone_scores, dict):
            raw_zone_scores = {}
        zone_scores_clean = {
            z: _clip(float(raw_zone_scores.get(z, 0.0)), 0.0, 1.0)
            for z in ANATOMICAL_ZONES
        }

        jaw_val = float(
            raw_frame.get("jaw_open", raw_frame.get("mouth_open_ratio", 0.0))
        )

        sanitized = {
            "brow_furrow": _clip(float(raw_frame.get("brow_furrow", 0.0)), 0.0, 1.0),
            "eye_squeeze": _clip(float(raw_frame.get("eye_squeeze", 0.0)), 0.0, 1.0),
            "eye_openness": _clip(float(raw_frame.get("eye_openness", 1.0)), 0.0, 2.0),
            "lip_raise": _clip(float(raw_frame.get("lip_raise", 0.0)), 0.0, 1.0),
            "jaw_open": _clip(jaw_val, 0.0, 1.0),
            "body_agitation": _clip(float(raw_frame.get("body_agitation", 0.0)), 0.0, 1.0),
            "guarded_zone": str(raw_frame.get("guarded_zone", "NONE")),
            "zone_confidence": _clip(float(raw_frame.get("zone_confidence", 0.0)), 0.0, 1.0),
            "guarding_lateral_bias": _clip(float(raw_frame.get("guarding_lateral_bias", 0.0)), -1.0, 1.0),
            "guarding_note": str(raw_frame.get("guarding_note", "")),
            "limb_asymmetry": _clip(float(raw_frame.get("limb_asymmetry", 0.0)), 0.0, 1.0),
            "avoided_side": str(raw_frame.get("avoided_side", "NONE")),
            "face_detected": bool(raw_frame.get("face_detected", False)),
            "pose_detected": bool(raw_frame.get("pose_detected", False)),
            "hands_detected_count": int(raw_frame.get("hands_detected_count", 0)),
            "visible_pose_landmarks": int(raw_frame.get("visible_pose_landmarks", 0)),
            "shoulder_width_m": float(
                raw_frame.get("shoulder_width_m", raw_frame.get("shoulder_width_norm", 0.0))
            ),
            "torso_tilt_deg": float(raw_frame.get("torso_tilt_deg", 0.0)),
            "left_wrist_velocity": max(0.0, float(raw_frame.get("left_wrist_velocity", 0.0))),
            "right_wrist_velocity": max(0.0, float(raw_frame.get("right_wrist_velocity", 0.0))),
            "left_leg_velocity": max(0.0, float(raw_frame.get("left_leg_velocity", 0.0))),
            "right_leg_velocity": max(0.0, float(raw_frame.get("right_leg_velocity", 0.0))),
            "head_velocity": max(0.0, float(raw_frame.get("head_velocity", 0.0))),
            "torso_velocity": max(0.0, float(raw_frame.get("torso_velocity", 0.0))),
            "limb_velocity_variance": max(
                0.0, float(raw_frame.get("limb_velocity_variance", 0.0))
            ),
            "zone_scores": zone_scores_clean,
        }
        self.window.append(sanitized)

        frames = list(self.window)
        recent = frames[-20:] if len(frames) >= 20 else frames  # ~0.8s sub-window

        # Blink (<300ms) & brief twitch suppression via percentile + moving average
        brow_smooth = 0.60 * _percentile([f["brow_furrow"] for f in recent], 50.0) + (
            0.40 * (sum(f["brow_furrow"] for f in recent) / len(recent))
        )
        eye_squeeze_smooth = 0.65 * _percentile(
            [f["eye_squeeze"] for f in recent], 45.0
        ) + 0.35 * _percentile([f["eye_squeeze"] for f in frames], 50.0)

        lip_recent_med = _percentile([f["lip_raise"] for f in recent], 50.0)
        lip_recent_avg = sum(f["lip_raise"] for f in recent) / len(recent)
        lip_smooth = 0.60 * lip_recent_med + 0.40 * lip_recent_avg

        jaw_open_med = _percentile([f["jaw_open"] for f in recent], 50.0)
        eye_openness_smooth = _percentile([f["eye_openness"] for f in recent], 50.0)

        # Talking / yawn artifact suppression when jawOpen > 0.45
        if jaw_open_med > 0.45 and brow_smooth < 0.22 and eye_squeeze_smooth < 0.22:
            lip_smooth *= 0.25

        agitation_window = frames[-38:] if len(frames) >= 38 else frames  # ~1.5s
        body_agitation_smooth = 0.50 * (
            sum(f["body_agitation"] for f in agitation_window) / len(agitation_window)
        ) + 0.50 * _percentile([f["body_agitation"] for f in agitation_window], 75.0)

        # Weighted PSPI/CPOT composite pain score (0.0 - 10.0)
        facial_pspi = (
            (0.36 * brow_smooth) + (0.34 * eye_squeeze_smooth) + (0.30 * lip_smooth)
        )
        co_activation = 0.0
        if brow_smooth > 0.30 and eye_squeeze_smooth > 0.30:
            co_activation += 0.08
        if brow_smooth > 0.30 and lip_smooth > 0.30:
            co_activation += 0.06

        if facial_pspi < 0.12:
            pain_raw = 10.0 * (0.82 * facial_pspi + 0.12 * min(body_agitation_smooth, 0.45))
        else:
            pain_raw = 10.0 * (
                (0.82 * facial_pspi) + (0.18 * body_agitation_smooth) + co_activation
            )
        pain_score = round(_clip(pain_raw, 0.0, 10.0), 2)

        distress_type = self._classify_distress(
            pain_score=pain_score,
            facial_pspi=facial_pspi,
            eye_openness=eye_openness_smooth,
            body_agitation=body_agitation_smooth,
        )

        sedation_rass = self._estimate_rass(
            pain_score=pain_score,
            body_agitation=body_agitation_smooth,
            eye_openness=eye_openness_smooth,
            eye_squeeze=eye_squeeze_smooth,
        )

        suspected_location = self._localize_pain(
            pain_score=pain_score,
            recent_frames=recent,
        )

        # Agentic Alarm-Fatigue Filter: alert ONLY if pain >= 6.0 continuously for >= 4.0s
        alert_duration_sec = 0.0
        newly_triggered_alert = False
        if pain_score >= ALERT_PAIN_THRESHOLD:
            if self.pain_high_since is None:
                self.pain_high_since = now_mono
            alert_duration_sec = now_mono - self.pain_high_since
            if alert_duration_sec >= ALERT_PERSISTENCE_SEC:
                if not self.alert_active:
                    self.alert_active = True
                    newly_triggered_alert = True
                    self.llm_recommendation = None
                    self.llm_recommendation_source = "deterministic"
                    severity = "CRITICAL" if pain_score >= 8.0 else "HIGH"
                    trigger_reason = (
                        f"Sustained pain score {pain_score:.1f}/10 for "
                        f">= {ALERT_PERSISTENCE_SEC:.0f}s "
                        f"({distress_type['label']})"
                    )
                    self.active_alert_id = database.insert_alert(
                        bed_id=self.bed_id,
                        severity=severity,
                        suspected_zone=suspected_location["zone"],
                        trigger_reason=trigger_reason,
                        timestamp=now_iso,
                    )
        else:
            self.pain_high_since = None
            self.alert_active = False
            self.active_alert_id = None
            self.llm_recommendation = None
            self.llm_recommendation_source = "deterministic"
            self._llm_queried_alert_id = None

        if self.alert_active and self.llm_recommendation:
            nurse_recommendation = self.llm_recommendation
            rec_source = self.llm_recommendation_source
        else:
            nurse_recommendation = self._build_deterministic_recommendation(
                bed_id=self.bed_id,
                pain_score=pain_score,
                alert_active=self.alert_active,
                distress_label=distress_type["label"],
                suspected_location=suspected_location,
                sedation_rass=sedation_rass,
            )
            rec_source = "deterministic"

        # Accumulate for 1-second SQLite aggregation
        self.sec_accumulator.append(
            {
                "pain_score": pain_score,
                "distress_type": distress_type["label"],
                "suspected_zone": suspected_location["zone"],
                "zone_confidence": suspected_location["confidence"],
                "rass_level": sedation_rass,
                "brow_furrow": brow_smooth,
                "eye_squeeze": eye_squeeze_smooth,
                "lip_raise": lip_smooth,
                "body_agitation": body_agitation_smooth,
            }
        )
        if (now_mono - self.last_db_log_time) >= TELEMETRY_LOG_INTERVAL_SEC:
            self._flush_one_second_snapshot(now_iso, now_mono)

        # Smoothed 3D full-body statistics
        left_wrist_vel_smooth = sum(f["left_wrist_velocity"] for f in recent) / len(recent)
        right_wrist_vel_smooth = sum(f["right_wrist_velocity"] for f in recent) / len(recent)
        left_leg_vel_smooth = sum(f["left_leg_velocity"] for f in recent) / len(recent)
        right_leg_vel_smooth = sum(f["right_leg_velocity"] for f in recent) / len(recent)
        head_vel_smooth = sum(f["head_velocity"] for f in recent) / len(recent)
        torso_vel_smooth = sum(f["torso_velocity"] for f in recent) / len(recent)
        vel_variance_smooth = sum(f["limb_velocity_variance"] for f in recent) / len(recent)
        limb_asym_smooth = _percentile([f["limb_asymmetry"] for f in recent], 50.0)
        torso_tilt_smooth = _percentile([f["torso_tilt_deg"] for f in recent], 50.0)
        lateral_bias_smooth = sum(f["guarding_lateral_bias"] for f in recent) / len(recent)

        avoided_votes = [
            f["avoided_side"] for f in recent if f["avoided_side"] in ("LEFT", "RIGHT")
        ]
        avoided_side_dom = (
            Counter(avoided_votes).most_common(1)[0][0]
            if avoided_votes and limb_asym_smooth >= 0.30
            else "NONE"
        )
        zone_scores_smooth = {
            z: round(sum(f["zone_scores"][z] for f in recent) / len(recent), 3)
            for z in ANATOMICAL_ZONES
        }
        raw_zone_dists = raw_frame.get("zone_distances")
        if not isinstance(raw_zone_dists, dict):
            raw_zone_dists = {z: None for z in ANATOMICAL_ZONES}
        raw_keypoints = raw_frame.get("pose_keypoints")
        if not isinstance(raw_keypoints, dict):
            raw_keypoints = {}
        raw_head_pose = raw_frame.get("head_pose_deg")
        if not isinstance(raw_head_pose, dict):
            raw_head_pose = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}

        body_statistics: Dict[str, Any] = {
            "face_detected": sanitized["face_detected"],
            "pose_detected": sanitized["pose_detected"],
            "hands_detected_count": sanitized["hands_detected_count"],
            "visible_pose_landmarks": sanitized["visible_pose_landmarks"],
            "shoulder_width_m": round(sanitized["shoulder_width_m"], 4),
            "body_agitation": round(body_agitation_smooth, 3),
            "sedation_rass": sedation_rass,
            "left_wrist_velocity": round(left_wrist_vel_smooth, 3),
            "right_wrist_velocity": round(right_wrist_vel_smooth, 3),
            "left_leg_velocity": round(left_leg_vel_smooth, 3),
            "right_leg_velocity": round(right_leg_vel_smooth, 3),
            "head_velocity": round(head_vel_smooth, 3),
            "torso_velocity": round(torso_vel_smooth, 3),
            "limb_velocity_variance": round(vel_variance_smooth, 4),
            "limb_asymmetry": round(limb_asym_smooth, 3),
            "avoided_side": avoided_side_dom,
            "torso_tilt_deg": round(torso_tilt_smooth, 2),
            "head_pose_deg": raw_head_pose,
            "guarded_zone": suspected_location["zone"],
            "zone_confidence": suspected_location["confidence"],
            "guarding_lateral_bias": round(lateral_bias_smooth, 3),
            "guarding_note": sanitized["guarding_note"],
            "zone_scores": zone_scores_smooth,
            "zone_distances_m": raw_zone_dists,
            "pose_keypoints": raw_keypoints,
        }

        packet: Dict[str, Any] = {
            "bed_id": self.bed_id,
            "timestamp": now_iso,
            "pain_score": pain_score,
            "alert_active": self.alert_active,
            "alert_duration_sec": round(alert_duration_sec, 2),
            "active_alert_id": self.active_alert_id,
            "distress_type": distress_type,
            "suspected_location": suspected_location,
            "sedation_rass": sedation_rass,
            "action_units": {
                "brow_furrow": round(brow_smooth, 3),
                "eye_squeeze": round(eye_squeeze_smooth, 3),
                "lip_raise": round(lip_smooth, 3),
                "jaw_open": round(jaw_open_med, 3),
                "eye_openness": round(eye_openness_smooth, 3),
                "body_agitation": round(body_agitation_smooth, 3),
            },
            "body_statistics": body_statistics,
            "nurse_recommendation": nurse_recommendation,
            "recommendation_source": rec_source,
            "landmarks": raw_frame.get("landmarks", []),
            "calibrated": bool(raw_frame.get("calibrated", False)),
            "calibrating": bool(raw_frame.get("calibrating", False)),
            "_newly_triggered_alert": newly_triggered_alert,
        }
        self.latest_packet = packet
        return packet

    def _flush_one_second_snapshot(self, now_iso: str, now_mono: float) -> None:
        """Persist 1-second averaged telemetry and periodically update medication efficacy."""
        if not self.sec_accumulator:
            return
        n = len(self.sec_accumulator)
        avg_pain = sum(x["pain_score"] for x in self.sec_accumulator) / n
        avg_brow = sum(x["brow_furrow"] for x in self.sec_accumulator) / n
        avg_eye = sum(x["eye_squeeze"] for x in self.sec_accumulator) / n
        avg_lip = sum(x["lip_raise"] for x in self.sec_accumulator) / n
        avg_ag = sum(x["body_agitation"] for x in self.sec_accumulator) / n
        avg_zone_conf = sum(x["zone_confidence"] for x in self.sec_accumulator) / n

        dom_distress = Counter(x["distress_type"] for x in self.sec_accumulator).most_common(1)[0][0]
        dom_zone = Counter(x["suspected_zone"] for x in self.sec_accumulator).most_common(1)[0][0]
        dom_rass = Counter(x["rass_level"] for x in self.sec_accumulator).most_common(1)[0][0]

        database.insert_telemetry(
            bed_id=self.bed_id,
            pain_score=avg_pain,
            distress_type=dom_distress,
            suspected_zone=dom_zone,
            zone_confidence=avg_zone_conf,
            rass_level=dom_rass,
            brow_furrow=avg_brow,
            eye_squeeze=avg_eye,
            lip_raise=avg_lip,
            body_agitation=avg_ag,
            timestamp=now_iso,
        )

        if (now_mono - self.last_med_eval_time) >= MED_EFFICACY_EVAL_INTERVAL_SEC:
            self.last_med_eval_time = now_mono
            latest_med = database.get_latest_medication(self.bed_id)
            if latest_med is not None:
                try:
                    med_dt = datetime.fromisoformat(latest_med["timestamp"])
                    now_dt = datetime.now(timezone.utc)
                    if (now_dt - med_dt).total_seconds() >= 5.0:
                        database.evaluate_medication_efficacy(self.bed_id, avg_pain)
                except ValueError:
                    pass

        self.sec_accumulator.clear()
        self.last_db_log_time = now_mono

    @staticmethod
    def _classify_distress(
        pain_score: float,
        facial_pspi: float,
        eye_openness: float,
        body_agitation: float,
    ) -> Dict[str, Any]:
        if pain_score >= 3.5 and facial_pspi >= 0.22:
            conf = _clip(0.55 + (pain_score / 10.0) * 0.42, 0.55, 0.98)
            return {"label": "Acute Physical Pain", "confidence": round(conf, 3)}

        if body_agitation >= 0.42 and eye_openness >= 1.08 and facial_pspi < 0.24:
            conf = _clip(
                0.55 + (body_agitation * 0.28) + ((eye_openness - 1.0) * 0.25),
                0.55,
                0.96,
            )
            return {"label": "ICU Delirium / Agitation", "confidence": round(conf, 3)}

        calm_factor = 1.0 - max(pain_score / 10.0, body_agitation)
        conf = _clip(0.60 + (calm_factor * 0.37), 0.55, 0.99)
        return {"label": "Calm / Baseline Comfort", "confidence": round(conf, 3)}

    @staticmethod
    def _estimate_rass(
        pain_score: float,
        body_agitation: float,
        eye_openness: float,
        eye_squeeze: float,
    ) -> str:
        if body_agitation >= 0.62:
            return "+2 Agitated"
        if body_agitation >= 0.28 or (pain_score >= 5.5 and body_agitation >= 0.15):
            return "+1 Restless"
        if body_agitation < 0.06 and eye_openness < 0.55 and eye_squeeze < 0.30:
            return "-3 Moderate Sedation"
        return "0 Alert & Calm"

    @staticmethod
    def _localize_pain(
        pain_score: float,
        recent_frames: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if pain_score < LOCALIZATION_PAIN_THRESHOLD:
            last_note = recent_frames[-1].get("guarding_note", "") if recent_frames else ""
            cue = (
                last_note
                if "suppressed" in last_note.lower()
                else "No active pain >= 4.0 requiring localization"
            )
            return {
                "zone": "NONE",
                "confidence": 0.0,
                "cue": cue,
            }

        zone_votes: List[str] = []
        zone_confs: Dict[str, List[float]] = {}
        for f in recent_frames:
            z = f["guarded_zone"]
            c = f["zone_confidence"]
            if z != "NONE" and c >= 0.25:
                zone_votes.append(z)
                zone_confs.setdefault(z, []).append(c)

        if zone_votes:
            top_zone, _count = Counter(zone_votes).most_common(1)[0]
            mean_conf = sum(zone_confs[top_zone]) / len(zone_confs[top_zone])
            readable = top_zone.replace("_", " ").lower()
            return {
                "zone": top_zone,
                "confidence": round(_clip(mean_conf, 0.1, 0.99), 3),
                "cue": f"3D protective guarding over {readable}",
            }

        asym_vals = [f["limb_asymmetry"] for f in recent_frames]
        mean_asym = sum(asym_vals) / len(asym_vals) if asym_vals else 0.0
        avoided_sides = [
            f["avoided_side"] for f in recent_frames if f["avoided_side"] in ("LEFT", "RIGHT")
        ]
        if mean_asym >= 0.40 and avoided_sides:
            side = Counter(avoided_sides).most_common(1)[0][0]
            # Check if lower-limb velocity variance dominates vs upper limb
            mean_l_leg = sum(f["left_leg_velocity"] for f in recent_frames) / len(recent_frames)
            mean_r_leg = sum(f["right_leg_velocity"] for f in recent_frames) / len(recent_frames)
            mean_l_arm = sum(f["left_wrist_velocity"] for f in recent_frames) / len(recent_frames)
            mean_r_arm = sum(f["right_wrist_velocity"] for f in recent_frames) / len(recent_frames)
            if max(mean_l_leg, mean_r_leg) > max(mean_l_arm, mean_r_arm):
                zone = "LEFT_LOWER_LIMB" if side == "LEFT" else "RIGHT_LOWER_LIMB"
                limb_desc = "lower extremity"
            else:
                zone = "LEFT_SHOULDER" if side == "LEFT" else "RIGHT_SHOULDER"
                limb_desc = "upper extremity"
            return {
                "zone": zone,
                "confidence": round(_clip(mean_asym * 0.85, 0.35, 0.88), 3),
                "cue": f"3D unilateral mobility avoidance ({side.lower()} {limb_desc})",
            }

        return {
            "zone": "GENERALIZED_NON_LOCALIZED",
            "confidence": 0.40,
            "cue": "Facial pain grimace without localized 3D limb guarding",
        }

    @staticmethod
    def _build_deterministic_recommendation(
        bed_id: str,
        pain_score: float,
        alert_active: bool,
        distress_label: str,
        suspected_location: Dict[str, Any],
        sedation_rass: str,
    ) -> str:
        zone = suspected_location["zone"]
        if alert_active:
            profile = database.get_patient_context(bed_id)
            latest_med = database.get_latest_medication(bed_id)
            med_summary = _format_last_med_elapsed(latest_med)
            if profile is not None:
                return (
                    f"ALERT: Sustained {pain_score:.1f}/10 pain with 3D guarding at {zone}, "
                    f"consistent with {profile['surgical_history']}. "
                    f"Last analgesic: {med_summary}; consider order ({profile['active_analgesic_order']})."
                )
            if zone not in ("NONE", "GENERALIZED_NON_LOCALIZED"):
                return (
                    f"URGENT: Sustained high pain ({pain_score:.1f}/10) with 3D guarding at "
                    f"{zone}. Last analgesic: {med_summary}; perform bedside exam and review PRN analgesia."
                )
            return (
                f"URGENT: Sustained non-verbal pain ({pain_score:.1f}/10). "
                f"Last analgesic: {med_summary}; assess comfort and ventilator/line synchrony."
            )

        if distress_label == "ICU Delirium / Agitation":
            return (
                f"RASS {sedation_rass}: Agitation with wide-eyed vigilance without pain "
                f"grimace. Perform CAM-ICU delirium screen, verbal reorientation, and check "
                f"tube/catheter security."
            )

        if pain_score >= 4.0:
            return (
                f"Moderate discomfort ({pain_score:.1f}/10, {zone}). Monitor progression "
                f"and consider repositioning or comfort measures."
            )

        if sedation_rass.startswith("-3"):
            return (
                "Moderate sedation profile (-3). Maintain routine neuro checks and "
                "scheduled sedation interruption assessment."
            )

        return "Patient comfortable near baseline. Continue routine 3D non-verbal surveillance."


class ConnectionHub:
    """Thread/async-safe registry for edge vision producers and dashboard consumers."""

    def __init__(self) -> None:
        self.edge_clients: Set[WebSocket] = set()
        self.dashboard_clients: Set[WebSocket] = set()
        self.bed_states: Dict[str, BedClinicalState] = {}
        self._lock = asyncio.Lock()

    def get_or_create_bed(self, bed_id: str) -> BedClinicalState:
        if bed_id not in self.bed_states:
            self.bed_states[bed_id] = BedClinicalState(bed_id=bed_id)
        return self.bed_states[bed_id]

    async def register_edge(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self.edge_clients.add(ws)

    async def unregister_edge(self, ws: WebSocket) -> None:
        async with self._lock:
            self.edge_clients.discard(ws)

    async def register_dashboard(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self.dashboard_clients.add(ws)
            snapshots = [
                {k: v for k, v in state.latest_packet.items() if not k.startswith("_")}
                for state in self.bed_states.values()
                if state.latest_packet is not None
            ]
        for pkt in snapshots:
            try:
                await ws.send_json(pkt)
            except Exception:
                await self.unregister_dashboard(ws)
                break

    async def unregister_dashboard(self, ws: WebSocket) -> None:
        async with self._lock:
            self.dashboard_clients.discard(ws)

    async def broadcast_dashboard(self, packet: Dict[str, Any]) -> None:
        async with self._lock:
            clients = list(self.dashboard_clients)
        if not clients:
            return
        clean_packet = {k: v for k, v in packet.items() if not k.startswith("_")}
        payload = json.dumps(clean_packet, separators=(",", ":"))
        dead: List[WebSocket] = []
        for client in clients:
            try:
                await client.send_text(payload)
            except Exception:
                dead.append(client)
        if dead:
            async with self._lock:
                for client in dead:
                    self.dashboard_clients.discard(client)

    async def send_edge_command(self, command: str) -> int:
        """Forward a command (e.g. CALIBRATE) to all connected edge vision clients."""
        async with self._lock:
            clients = list(self.edge_clients)
        delivered = 0
        dead: List[WebSocket] = []
        msg = json.dumps({"command": command})
        for client in clients:
            try:
                await client.send_text(msg)
                delivered += 1
            except Exception:
                dead.append(client)
        if dead:
            async with self._lock:
                for client in dead:
                    self.edge_clients.discard(client)
        return delivered


hub = ConnectionHub()


async def run_llm_alert_contextualizer(
    state: BedClinicalState,
    packet_snapshot: Dict[str, Any],
) -> None:
    """
    Asynchronous event-driven clinical agent querying local Ollama (`llama3.2:3b`)
    on sustained pain spikes (`pain_score >= 6.0` for `>= 4s`). Non-blocking with
    a 3.0s timeout fail-safe.
    """
    alert_id = packet_snapshot.get("active_alert_id")
    if state.llm_task_inflight or (alert_id is not None and state._llm_queried_alert_id == alert_id):
        return

    state.llm_task_inflight = True
    state._llm_queried_alert_id = alert_id
    try:
        bed_id = state.bed_id
        profile = database.get_patient_context(bed_id)
        latest_med = database.get_latest_medication(bed_id)
        med_info = _format_last_med_elapsed(latest_med)

        loc = packet_snapshot.get("suspected_location", {})
        bs = packet_snapshot.get("body_statistics", {})
        aus = packet_snapshot.get("action_units", {})

        profile_str = (
            f"Patient {profile['patient_name']} (Age {profile['age']}), "
            f"Surgical History: {profile['surgical_history']}, "
            f"Allergies: {profile['allergies']}, "
            f"Active Analgesic Order: {profile['active_analgesic_order']}."
            if profile is not None
            else f"Bed {bed_id}: No surgical history profile on file."
        )

        prompt = (
            "You are an ICU clinical decision-support nurse assistant. "
            "Respond in EXACTLY 2 concise, clinical sentences (no bullet points, no markdown).\n"
            f"Patient Context: {profile_str}\n"
            f"3D Pain Telemetry: Pain Score {packet_snapshot.get('pain_score')}/10, "
            f"Distress: {packet_snapshot.get('distress_type', {}).get('label')}, "
            f"RASS: {packet_snapshot.get('sedation_rass')}, "
            f"3D Guarded Zone: {loc.get('zone')} (confidence {loc.get('confidence')}), "
            f"3D Zone Distances (m): {json.dumps(bs.get('zone_distances_m', {}))}, "
            f"Limb Asymmetry: {bs.get('limb_asymmetry')} (avoided: {bs.get('avoided_side')}), "
            f"Action Units: brow={aus.get('brow_furrow')}, eye={aus.get('eye_squeeze')}, lip={aus.get('lip_raise')}.\n"
            f"Medication Status: {med_info}.\n"
            "Correlate the 3D anatomical guarding with the patient's surgical history and note "
            "the time since last analgesic with a clear bedside nursing action."
        )

        llm_reply = await query_ollama_safe(prompt, timeout_sec=OLLAMA_TIMEOUT_SEC)
        if llm_reply and state.alert_active and state.active_alert_id == alert_id:
            clean_reply = " ".join(llm_reply.split())
            state.llm_recommendation = clean_reply
            state.llm_recommendation_source = f"ollama:{OLLAMA_MODEL}"
            if state.latest_packet is not None:
                state.latest_packet["nurse_recommendation"] = clean_reply
                state.latest_packet["recommendation_source"] = state.llm_recommendation_source
                await hub.broadcast_dashboard(state.latest_packet)
    finally:
        state.llm_task_inflight = False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize offline SQLite database on startup and close cleanly on shutdown."""
    db = database.get_db()
    yield
    db.close()


app = FastAPI(
    title="Silent Voice AI — 3D Spatial + Offline Agentic Clinical Backend",
    version="2.0.0",
    description="100% offline backend combining 3D spatial CV telemetry, SQLite clinical context, and Ollama llama3.2:3b fail-safe agent.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/sample-monitor", include_in_schema=False)
async def serve_sample_dashboard() -> FileResponse:
    """Serve the fallback lightweight single-file status monitor if present."""
    page_path = Path(__file__).resolve().parent / "dashboard.html"
    if not page_path.is_file():
        raise HTTPException(status_code=404, detail="Sample dashboard.html not found")
    return FileResponse(page_path, media_type="text/html")


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    """Offline health & active connection status endpoint."""
    return {
        "status": "ok",
        "mode": "100%_offline",
        "llm_agent": {"provider": "ollama", "model": OLLAMA_MODEL, "url": OLLAMA_GENERATE_URL},
        "edge_streams_connected": len(hub.edge_clients),
        "dashboards_connected": len(hub.dashboard_clients),
        "active_beds": list(hub.bed_states.keys()),
        "timestamp": database.utc_now_iso(),
    }


@app.websocket("/ws/edge")
async def websocket_edge_ingest(websocket: WebSocket) -> None:
    """
    Receives 3D anonymized kinematic JSON frames from `vision_engine.py`,
    runs real-time fast-path scoring, triggers non-blocking Ollama clinical agent
    on sustained pain spikes, and forwards CALIBRATE commands back to the edge.
    """
    await hub.register_edge(websocket)
    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                frame_data = json.loads(raw_text)
            except json.JSONDecodeError:
                continue
            if not isinstance(frame_data, dict):
                continue

            bed_id = str(frame_data.get("bed_id") or "ICU-BED-04")
            state = hub.get_or_create_bed(bed_id)
            packet = state.process_frame(frame_data)

            if packet.get("_newly_triggered_alert") and not state.llm_task_inflight:
                asyncio.create_task(run_llm_alert_contextualizer(state, dict(packet)))

            await hub.broadcast_dashboard(packet)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        await hub.unregister_edge(websocket)


@app.websocket("/ws/dashboard")
async def websocket_dashboard_stream(websocket: WebSocket) -> None:
    """
    Streams real-time clinical telemetry JSON to connected nurse dashboard clients
    and accepts control commands (e.g., {"command": "CALIBRATE"}).
    """
    await hub.register_dashboard(websocket)
    try:
        while True:
            raw_msg = await websocket.receive_text()
            text = raw_msg.strip()
            if not text:
                continue

            if text.upper() == "CALIBRATE":
                await hub.send_edge_command("CALIBRATE")
                continue

            try:
                cmd_obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(cmd_obj, dict):
                continue

            command = str(cmd_obj.get("command", "")).strip().upper()
            if command == "CALIBRATE":
                await hub.send_edge_command("CALIBRATE")
            elif command == "ACKNOWLEDGE_ALERT" and "alert_id" in cmd_obj:
                try:
                    alert_id = int(cmd_obj["alert_id"])
                    database.acknowledge_alert(alert_id)
                except (TypeError, ValueError):
                    pass
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        await hub.unregister_dashboard(websocket)


@app.post("/api/calibrate")
async def trigger_calibration(_body: Optional[CalibrateRequest] = None) -> Dict[str, Any]:
    """Trigger 5-second personal resting baseline calibration on connected edge cameras."""
    sent = await hub.send_edge_command("CALIBRATE")
    return {
        "status": "sent" if sent > 0 else "no_edge_client_connected",
        "edge_clients_notified": sent,
        "timestamp": database.utc_now_iso(),
    }


@app.post("/api/medication")
async def record_medication(payload: MedicationRequest) -> Dict[str, Any]:
    """
    Log an analgesic medication administration along with the patient's
    current pain score at the exact moment of administration.
    """
    bed_id = payload.bed_id.strip()
    current_pain = 0.0

    state = hub.bed_states.get(bed_id)
    if state is not None and state.latest_packet is not None:
        current_pain = float(state.latest_packet["pain_score"])
    else:
        latest_db = database.get_latest_telemetry(bed_id)
        if latest_db is not None:
            current_pain = float(latest_db["pain_score"])

    record = database.log_medication(
        bed_id=bed_id,
        drug_name=payload.drug_name,
        dosage=payload.dosage,
        current_pain=current_pain,
    )
    return {
        "status": "logged",
        "medication": record,
    }


@app.post("/api/alerts/{alert_id}/acknowledge")
async def acknowledge_clinical_alert(alert_id: int) -> Dict[str, Any]:
    """Mark a clinical alert as acknowledged by nursing staff."""
    updated = database.acknowledge_alert(alert_id)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    return {
        "status": "acknowledged",
        "alert_id": alert_id,
        "timestamp": database.utc_now_iso(),
    }


@app.get("/api/patient/{bed_id}")
async def get_patient_profile(bed_id: str) -> Dict[str, Any]:
    """Return patient surgical history, allergies, and active analgesic order for a bed."""
    profile = database.get_patient_context(bed_id)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Patient profile for {bed_id} not found")
    return profile


@app.get("/api/history/{bed_id}")
async def get_bed_history(bed_id: str, limit: int = 100) -> Dict[str, Any]:
    """Return the last 100 telemetry points and medication markers for timeline charts."""
    return database.get_history(bed_id=bed_id, limit=limit)


@app.get("/api/body-stats/{bed_id}")
async def get_body_statistics(bed_id: str, limit: int = 300) -> Dict[str, Any]:
    """
    Return the latest live 3D full-body biomechanical statistics along with
    aggregated historical body agitation, RASS, and 7-zone guarding distribution.
    """
    state = hub.bed_states.get(bed_id)
    live_body = (
        state.latest_packet.get("body_statistics")
        if state is not None and state.latest_packet is not None
        else None
    )

    hist = database.get_history(bed_id=bed_id, limit=limit)
    rows = hist.get("telemetry", [])
    if rows:
        ags = [float(r["body_agitation"]) for r in rows]
        rass_counts = dict(Counter(str(r["rass_level"]) for r in rows))
        zone_counts = dict(Counter(str(r["suspected_zone"]) for r in rows))
        dom_rass = max(rass_counts, key=lambda k: rass_counts[k])
        historical_summary: Dict[str, Any] = {
            "sample_count": len(rows),
            "mean_body_agitation": round(sum(ags) / len(ags), 3),
            "peak_body_agitation": round(max(ags), 3),
            "dominant_rass": dom_rass,
            "rass_distribution": rass_counts,
            "zone_distribution": zone_counts,
        }
    else:
        historical_summary = {
            "sample_count": 0,
            "mean_body_agitation": 0.0,
            "peak_body_agitation": 0.0,
            "dominant_rass": "Unavailable",
            "rass_distribution": {},
            "zone_distribution": {},
        }

    return {
        "bed_id": bed_id,
        "timestamp": database.utc_now_iso(),
        "live": live_body,
        "historical_summary": historical_summary,
    }


@app.get("/api/shift-report/{bed_id}")
async def get_shift_handoff_report(bed_id: str, shift_hours: int = 12) -> Dict[str, Any]:
    """
    Synthesize SQLite shift logs and patient surgical history into a professional
    EMR shift handoff note using local Ollama (`llama3.2:3b`, 3.0s timeout), with
    automatic deterministic offline fallback if Ollama is unavailable.
    """
    safe_hours = max(1, min(shift_hours, 72))
    deterministic_report = database.generate_shift_handoff_report(
        bed_id=bed_id,
        shift_hours=safe_hours,
    )
    ctx = database.get_shift_context_data(bed_id=bed_id, shift_hours=safe_hours)

    prompt = (
        "You are an ICU Nurse Practitioner writing a concise, professional SBAR EMR "
        "shift handoff note based ONLY on the verified telemetry and clinical records below. "
        "Do not invent vitals or medications not present.\n\n"
        f"{deterministic_report}"
    )

    llm_report = await query_ollama_safe(prompt, timeout_sec=OLLAMA_TIMEOUT_SEC)
    if llm_report:
        report_text = llm_report
        source = f"ollama:{OLLAMA_MODEL}"
    else:
        report_text = deterministic_report
        source = "deterministic_offline_fallback"

    return {
        "bed_id": bed_id,
        "shift_hours": safe_hours,
        "generated_at": database.utc_now_iso(),
        "source": source,
        "patient_context": ctx.get("patient_profile"),
        "report": report_text,
    }


FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIR), html=True),
        name="frontend",
    )


if __name__ == "__main__":
    uvicorn.run(
        "backend:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )

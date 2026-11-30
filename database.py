"""
Silent Voice AI (scilent voice ai) — Offline SQLite Persistence & Clinical Audit Layer.

Provides a thread-safe SQLite database manager (`icu_telemetry.db`) that stores:
1. `telemetry_logs`: 1-second aggregated kinematic & clinical scoring snapshots.
2. `medication_events`: Analgesic administrations with pre/post pain efficacy tracking.
3. `clinical_alerts`: Sustained pain/distress alerts with nurse acknowledgment state.
4. `patient_profiles`: Patient surgical history, allergies, and active analgesic orders
   (seeded with a default clinical profile for `ICU-BED-04`).

100% offline, deterministic, and built exclusively on Python's standard `sqlite3` library.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = str(Path(__file__).resolve().parent / "icu_telemetry.db")


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DatabaseManager:
    """Thread-safe SQLite manager for ICU telemetry, medications, alerts, and patient context."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH) -> None:
        self.db_path = db_path
        db_dir = os.path.dirname(os.path.abspath(self.db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.db_path,
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self._create_tables()
        self._seed_default_profiles()

    def _configure_pragmas(self) -> None:
        """Enable WAL mode and safe concurrency settings for local offline writes."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            self._conn.commit()

    def _create_tables(self) -> None:
        """Create required clinical tables and indexes if they do not already exist."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bed_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    pain_score REAL NOT NULL,
                    distress_type TEXT NOT NULL,
                    suspected_zone TEXT NOT NULL,
                    zone_confidence REAL NOT NULL,
                    rass_level TEXT NOT NULL,
                    brow_furrow REAL NOT NULL,
                    eye_squeeze REAL NOT NULL,
                    lip_raise REAL NOT NULL,
                    body_agitation REAL NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS medication_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bed_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    drug_name TEXT NOT NULL,
                    dosage TEXT NOT NULL,
                    pre_med_pain REAL NOT NULL,
                    post_med_pain REAL,
                    efficacy_verdict TEXT
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS clinical_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    bed_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    suspected_zone TEXT NOT NULL,
                    trigger_reason TEXT NOT NULL,
                    acknowledged INTEGER DEFAULT 0
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS patient_profiles (
                    bed_id TEXT PRIMARY KEY,
                    patient_name TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    surgical_history TEXT NOT NULL,
                    allergies TEXT NOT NULL,
                    active_analgesic_order TEXT NOT NULL
                );
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_telemetry_bed_ts "
                "ON telemetry_logs (bed_id, timestamp);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_medication_bed_ts "
                "ON medication_events (bed_id, timestamp);"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_bed_ts "
                "ON clinical_alerts (bed_id, timestamp);"
            )
            self._conn.commit()

    def _seed_default_profiles(self) -> None:
        """Seed the default demo clinical profile for ICU-BED-04 if absent."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT OR IGNORE INTO patient_profiles (
                    bed_id, patient_name, age, surgical_history, allergies, active_analgesic_order
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    "ICU-BED-04",
                    "Elena Vance (Demo ICU)",
                    62,
                    "Day 1 Post-Op Left Thoracotomy & Rib Fixation",
                    "Penicillin (Rash)",
                    "Morphine 2mg IV PRN q4h",
                ),
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    def get_patient_context(self, bed_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve clinical context (surgical history, allergies, active analgesic order)
        for a given bed_id so the Agentic AI can correlate 3D pain localization.
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT bed_id, patient_name, age, surgical_history, allergies, active_analgesic_order
                FROM patient_profiles
                WHERE bed_id = ?;
                """,
                (bed_id,),
            )
            row = cur.fetchone()
            return dict(row) if row is not None else None

    def upsert_patient_profile(
        self,
        bed_id: str,
        patient_name: str,
        age: int,
        surgical_history: str,
        allergies: str,
        active_analgesic_order: str,
    ) -> Dict[str, Any]:
        """Insert or update a patient clinical profile record."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO patient_profiles (
                    bed_id, patient_name, age, surgical_history, allergies, active_analgesic_order
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(bed_id) DO UPDATE SET
                    patient_name = excluded.patient_name,
                    age = excluded.age,
                    surgical_history = excluded.surgical_history,
                    allergies = excluded.allergies,
                    active_analgesic_order = excluded.active_analgesic_order;
                """,
                (
                    bed_id.strip(),
                    patient_name.strip(),
                    int(age),
                    surgical_history.strip(),
                    allergies.strip(),
                    active_analgesic_order.strip(),
                ),
            )
            self._conn.commit()
        return {
            "bed_id": bed_id.strip(),
            "patient_name": patient_name.strip(),
            "age": int(age),
            "surgical_history": surgical_history.strip(),
            "allergies": allergies.strip(),
            "active_analgesic_order": active_analgesic_order.strip(),
        }

    def insert_telemetry(
        self,
        bed_id: str,
        pain_score: float,
        distress_type: str,
        suspected_zone: str,
        zone_confidence: float,
        rass_level: str,
        brow_furrow: float,
        eye_squeeze: float,
        lip_raise: float,
        body_agitation: float,
        timestamp: Optional[str] = None,
    ) -> int:
        """Insert a 1-second aggregated telemetry snapshot and return its row ID."""
        ts = timestamp or utc_now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO telemetry_logs (
                    bed_id, timestamp, pain_score, distress_type,
                    suspected_zone, zone_confidence, rass_level,
                    brow_furrow, eye_squeeze, lip_raise, body_agitation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    bed_id,
                    ts,
                    round(float(pain_score), 2),
                    str(distress_type),
                    str(suspected_zone),
                    round(float(zone_confidence), 3),
                    str(rass_level),
                    round(float(brow_furrow), 3),
                    round(float(eye_squeeze), 3),
                    round(float(lip_raise), 3),
                    round(float(body_agitation), 3),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def log_medication(
        self,
        bed_id: str,
        drug_name: str,
        dosage: str,
        current_pain: float,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an analgesic administration with the patient's pre-medication pain score."""
        ts = timestamp or utc_now_iso()
        pre_pain = round(float(current_pain), 2)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO medication_events (
                    bed_id, timestamp, drug_name, dosage,
                    pre_med_pain, post_med_pain, efficacy_verdict
                ) VALUES (?, ?, ?, ?, ?, NULL, ?);
                """,
                (
                    bed_id,
                    ts,
                    drug_name.strip(),
                    dosage.strip(),
                    pre_pain,
                    "Pending post-administration assessment",
                ),
            )
            self._conn.commit()
            med_id = int(cur.lastrowid)

        return {
            "id": med_id,
            "bed_id": bed_id,
            "timestamp": ts,
            "drug_name": drug_name.strip(),
            "dosage": dosage.strip(),
            "pre_med_pain": pre_pain,
            "post_med_pain": None,
            "efficacy_verdict": "Pending post-administration assessment",
        }

    def evaluate_medication_efficacy(
        self,
        bed_id: str,
        current_pain: float,
    ) -> Optional[Dict[str, Any]]:
        """
        Compare the latest logged medication's pre_med_pain against current_pain
        and update post_med_pain and efficacy_verdict deterministically.
        """
        post_pain = round(float(current_pain), 2)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT id, bed_id, timestamp, drug_name, dosage, pre_med_pain
                FROM medication_events
                WHERE bed_id = ?
                ORDER BY id DESC
                LIMIT 1;
                """,
                (bed_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None

            pre_pain = float(row["pre_med_pain"])
            verdict = self._compute_efficacy_verdict(pre_pain, post_pain)

            cur.execute(
                """
                UPDATE medication_events
                SET post_med_pain = ?, efficacy_verdict = ?
                WHERE id = ?;
                """,
                (post_pain, verdict, row["id"]),
            )
            self._conn.commit()

            return {
                "id": int(row["id"]),
                "bed_id": row["bed_id"],
                "timestamp": row["timestamp"],
                "drug_name": row["drug_name"],
                "dosage": row["dosage"],
                "pre_med_pain": pre_pain,
                "post_med_pain": post_pain,
                "efficacy_verdict": verdict,
            }

    @staticmethod
    def _compute_efficacy_verdict(pre_pain: float, post_pain: float) -> str:
        """Deterministically classify analgesic response from pre/post pain scores."""
        if pre_pain <= 0.5:
            if post_pain <= 1.5:
                return f"Baseline maintained: Pain remained minimal ({post_pain:.1f}/10)"
            return (
                f"Insufficient response: Breakthrough pain emerged "
                f"({pre_pain:.1f} -> {post_pain:.1f})"
            )

        delta = pre_pain - post_pain
        pct_change = (delta / pre_pain) * 100.0

        if delta > 0:
            pct_int = int(round(pct_change))
            if pct_change >= 30.0 or (pre_pain >= 4.0 and post_pain <= 3.0):
                return f"Effective: Pain reduced by {pct_int}%"
            if post_pain >= 4.0:
                return (
                    f"Insufficient response: Pain reduced by {pct_int}% "
                    f"but remains elevated ({post_pain:.1f}/10)"
                )
            return f"Partial response: Pain reduced by {pct_int}%"

        if post_pain >= 4.0:
            return (
                f"Insufficient response: Pain remains elevated "
                f"({pre_pain:.1f} -> {post_pain:.1f})"
            )
        return f"No significant change: Pain stable at {post_pain:.1f}/10"

    def insert_alert(
        self,
        bed_id: str,
        severity: str,
        suspected_zone: str,
        trigger_reason: str,
        timestamp: Optional[str] = None,
    ) -> int:
        """Persist a clinical alert triggered by sustained high pain or distress."""
        ts = timestamp or utc_now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO clinical_alerts (
                    bed_id, timestamp, severity, suspected_zone, trigger_reason, acknowledged
                ) VALUES (?, ?, ?, ?, ?, 0);
                """,
                (bed_id, ts, severity, suspected_zone, trigger_reason),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def acknowledge_alert(self, alert_id: int) -> bool:
        """Mark a clinical alert as acknowledged by nursing staff. Returns True if updated."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                UPDATE clinical_alerts
                SET acknowledged = 1
                WHERE id = ?;
                """,
                (int(alert_id),),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get_latest_telemetry(self, bed_id: str) -> Optional[Dict[str, Any]]:
        """Fetch the most recent telemetry snapshot for a bed, or None if unavailable."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT *
                FROM telemetry_logs
                WHERE bed_id = ?
                ORDER BY id DESC
                LIMIT 1;
                """,
                (bed_id,),
            )
            row = cur.fetchone()
            return dict(row) if row is not None else None

    def get_latest_medication(self, bed_id: str) -> Optional[Dict[str, Any]]:
        """Fetch the most recent medication administration record for a bed."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT *
                FROM medication_events
                WHERE bed_id = ?
                ORDER BY id DESC
                LIMIT 1;
                """,
                (bed_id,),
            )
            row = cur.fetchone()
            return dict(row) if row is not None else None

    def get_history(self, bed_id: str, limit: int = 100) -> Dict[str, Any]:
        """
        Return the last `limit` telemetry points (chronological order),
        medication markers, and recent clinical alerts for timeline charting.
        """
        safe_limit = max(1, min(int(limit), 2000))
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT *
                FROM telemetry_logs
                WHERE bed_id = ?
                ORDER BY id DESC
                LIMIT ?;
                """,
                (bed_id, safe_limit),
            )
            telemetry_rows = [dict(r) for r in reversed(cur.fetchall())]

            if telemetry_rows:
                earliest_ts = telemetry_rows[0]["timestamp"]
                cur.execute(
                    """
                    SELECT *
                    FROM medication_events
                    WHERE bed_id = ? AND timestamp >= ?
                    ORDER BY id ASC;
                    """,
                    (bed_id, earliest_ts),
                )
                med_rows = [dict(r) for r in cur.fetchall()]
                if not med_rows:
                    cur.execute(
                        """
                        SELECT *
                        FROM medication_events
                        WHERE bed_id = ?
                        ORDER BY id DESC
                        LIMIT 20;
                        """,
                        (bed_id,),
                    )
                    med_rows = [dict(r) for r in reversed(cur.fetchall())]
            else:
                cur.execute(
                    """
                    SELECT *
                    FROM medication_events
                    WHERE bed_id = ?
                    ORDER BY id DESC
                    LIMIT 20;
                    """,
                    (bed_id,),
                )
                med_rows = [dict(r) for r in reversed(cur.fetchall())]

            cur.execute(
                """
                SELECT *
                FROM clinical_alerts
                WHERE bed_id = ?
                ORDER BY id DESC
                LIMIT 50;
                """,
                (bed_id,),
            )
            alert_rows = [dict(r) for r in cur.fetchall()]

        return {
            "bed_id": bed_id,
            "telemetry": telemetry_rows,
            "medications": med_rows,
            "alerts": alert_rows,
        }

    def get_shift_context_data(self, bed_id: str, shift_hours: int = 12) -> Dict[str, Any]:
        """Return structured shift logs + patient context for deterministic or LLM handoff synthesis."""
        cutoff_dt = datetime.now(timezone.utc) - timedelta(hours=shift_hours)
        cutoff_iso = cutoff_dt.isoformat(timespec="seconds")

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT *
                FROM telemetry_logs
                WHERE bed_id = ? AND timestamp >= ?
                ORDER BY timestamp ASC;
                """,
                (bed_id, cutoff_iso),
            )
            telemetry = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT *
                FROM medication_events
                WHERE bed_id = ? AND timestamp >= ?
                ORDER BY timestamp ASC;
                """,
                (bed_id, cutoff_iso),
            )
            meds = [dict(r) for r in cur.fetchall()]

            cur.execute(
                """
                SELECT *
                FROM clinical_alerts
                WHERE bed_id = ? AND timestamp >= ?
                ORDER BY timestamp ASC;
                """,
                (bed_id, cutoff_iso),
            )
            alerts = [dict(r) for r in cur.fetchall()]

        profile = self.get_patient_context(bed_id)
        return {
            "bed_id": bed_id,
            "shift_hours": shift_hours,
            "patient_profile": profile,
            "telemetry": telemetry,
            "medications": meds,
            "alerts": alerts,
        }

    def generate_shift_handoff_report(
        self,
        bed_id: str,
        shift_hours: int = 12,
    ) -> str:
        """
        Compile a deterministic, plain-English clinical EMR handoff summary string
        from the last shift's telemetry, peak pain episodes, guarded body zones,
        medication events, alerts, and patient profile. 100% offline.
        """
        ctx = self.get_shift_context_data(bed_id=bed_id, shift_hours=shift_hours)
        telemetry = ctx["telemetry"]
        meds = ctx["medications"]
        alerts = ctx["alerts"]
        profile = ctx["patient_profile"]
        generated_iso = utc_now_iso()

        lines: List[str] = [
            "========================================================================",
            f"ICU NON-VERBAL PAIN & DISTRESS SHIFT HANDOFF REPORT — BED: {bed_id}",
            f"Report Generated (UTC): {generated_iso} | Window: Last {shift_hours} Hours",
            "System: Silent Voice AI (3D Spatial CV + Offline Clinical Audit)",
            "========================================================================",
        ]

        if profile is not None:
            lines.extend(
                [
                    "",
                    "PATIENT CLINICAL CONTEXT:",
                    f"   - Patient: {profile['patient_name']} (Age {profile['age']})",
                    f"   - Surgical / Clinical History: {profile['surgical_history']}",
                    f"   - Allergies: {profile['allergies']}",
                    f"   - Active Analgesic Order: {profile['active_analgesic_order']}",
                ]
            )

        if not telemetry and not meds and not alerts:
            lines.extend(
                [
                    "",
                    "ASSESSMENT SUMMARY:",
                    f"No telemetry, medication, or alert records logged for {bed_id} "
                    f"within the last {shift_hours} hours.",
                    "",
                    "RECOMMENDATION:",
                    "Verify bedside camera stream connectivity and resume baseline calibration.",
                    "========================================================================",
                ]
            )
            return "\n".join(lines)

        lines.append("")
        lines.append("1. PAIN & AGITATION TELEMETRY OVERVIEW:")
        if telemetry:
            scores = [float(r["pain_score"]) for r in telemetry]
            avg_pain = sum(scores) / len(scores)
            max_pain = max(scores)
            min_pain = min(scores)
            latest = telemetry[-1]

            episodes: List[Dict[str, Any]] = []
            current_ep: Optional[Dict[str, Any]] = None
            for row in telemetry:
                score = float(row["pain_score"])
                if score >= 6.0:
                    if current_ep is None:
                        current_ep = {
                            "start": row["timestamp"],
                            "end": row["timestamp"],
                            "peak": score,
                            "zone": row["suspected_zone"],
                            "duration_sec": 1,
                        }
                    else:
                        current_ep["end"] = row["timestamp"]
                        current_ep["duration_sec"] += 1
                        if score > current_ep["peak"]:
                            current_ep["peak"] = score
                            current_ep["zone"] = row["suspected_zone"]
                else:
                    if current_ep is not None:
                        episodes.append(current_ep)
                        current_ep = None
            if current_ep is not None:
                episodes.append(current_ep)

            distress_counts = Counter(r["distress_type"] for r in telemetry)
            rass_counts = Counter(r["rass_level"] for r in telemetry)
            dominant_distress, dom_dist_cnt = distress_counts.most_common(1)[0]
            dominant_rass, dom_rass_cnt = rass_counts.most_common(1)[0]

            lines.append(
                f"   - Monitored Samples: {len(telemetry)} (~{len(telemetry) / 60.0:.1f} min of 1s epochs)"
            )
            lines.append(
                f"   - Pain Score (0-10): Mean = {avg_pain:.2f} | Min = {min_pain:.1f} | Peak = {max_pain:.1f}"
            )
            lines.append(
                f"   - Most Recent Status: Pain {float(latest['pain_score']):.1f}/10, "
                f"{latest['distress_type']}, RASS {latest['rass_level']}"
            )
            lines.append(
                f"   - Dominant Distress State: {dominant_distress} "
                f"({(dom_dist_cnt / len(telemetry)) * 100.0:.0f}% of monitored time)"
            )
            lines.append(
                f"   - Dominant Sedation/Agitation (RASS): {dominant_rass} "
                f"({(dom_rass_cnt / len(telemetry)) * 100.0:.0f}% of monitored time)"
            )
            lines.append(f"   - Severe Pain Episodes (Score >= 6.0): {len(episodes)}")
            if episodes:
                top_episodes = sorted(episodes, key=lambda e: e["peak"], reverse=True)[:5]
                for idx, ep in enumerate(top_episodes, start=1):
                    lines.append(
                        f"     * Episode {idx}: Peak {ep['peak']:.1f}/10 | "
                        f"Zone: {ep['zone']} | Duration: ~{ep['duration_sec']}s | "
                        f"Window: {ep['start']} to {ep['end']}"
                    )
        else:
            lines.append("   - No 1-second telemetry snapshots recorded during this window.")

        lines.append("")
        lines.append("2. 3D ANATOMICAL PAIN LOCALIZATION & GUARDING:")
        if telemetry:
            guarded = [
                r
                for r in telemetry
                if float(r["pain_score"]) >= 4.0
                and r["suspected_zone"] not in ("NONE", "GENERALIZED_NON_LOCALIZED", "")
            ]
            if guarded:
                zone_counts = Counter(r["suspected_zone"] for r in guarded)
                total_guarded = len(guarded)
                for zone, cnt in zone_counts.most_common(7):
                    confs = [
                        float(r["zone_confidence"])
                        for r in guarded
                        if r["suspected_zone"] == zone
                    ]
                    mean_conf = sum(confs) / len(confs)
                    pct = (cnt / total_guarded) * 100.0
                    lines.append(
                        f"   - {zone}: {cnt}s ({pct:.0f}% of localized guarding, "
                        f"mean confidence {mean_conf:.2f})"
                    )
            else:
                lines.append(
                    "   - No sustained focal anatomical guarding detected during active pain."
                )
        else:
            lines.append("   - Unavailable (no telemetry recorded).")

        lines.append("")
        lines.append("3. ANALGESIC ADMINISTRATION & EFFICACY:")
        if meds:
            for m in meds:
                post_str = (
                    f"{float(m['post_med_pain']):.1f}/10"
                    if m["post_med_pain"] is not None
                    else "Pending"
                )
                verdict = m["efficacy_verdict"] or "Pending post-administration assessment"
                lines.append(
                    f"   - [{m['timestamp']}] {m['drug_name']} ({m['dosage']}) | "
                    f"Pre-Med Pain: {float(m['pre_med_pain']):.1f}/10 -> "
                    f"Post-Med Pain: {post_str} | Verdict: {verdict}"
                )
        else:
            lines.append("   - No analgesic medication events logged during this shift.")

        lines.append("")
        lines.append("4. CLINICAL ALERTS & ESCALATIONS:")
        if alerts:
            ack_count = sum(1 for a in alerts if int(a["acknowledged"]) == 1)
            unack_count = len(alerts) - ack_count
            lines.append(
                f"   - Total Alerts Triggered: {len(alerts)} "
                f"(Acknowledged: {ack_count} | Unacknowledged: {unack_count})"
            )
            for a in alerts[-10:]:
                status_tag = "ACK" if int(a["acknowledged"]) == 1 else "UNACK"
                lines.append(
                    f"   - [{a['timestamp']}] [{status_tag}] {a['severity']} | "
                    f"Zone: {a['suspected_zone']} | Reason: {a['trigger_reason']}"
                )
        else:
            lines.append("   - Zero sustained pain alerts triggered during this shift.")

        lines.append("")
        lines.append("5. INCOMING NURSE HANDOFF RECOMMENDATION:")
        if telemetry and max(float(r["pain_score"]) for r in telemetry) >= 6.0:
            lines.append(
                "   - Patient experienced high-intensity non-verbal pain episodes (>= 6.0/10). "
                "Prioritize focused physical exam of the primary guarded zone(s), verify "
                "analgesic schedule efficacy, and review unacknowledged clinical alerts."
            )
        elif telemetry and any(
            "Delirium" in str(r["distress_type"]) for r in telemetry
        ):
            lines.append(
                "   - Signs of ICU agitation/delirium observed without strong focal pain grimace. "
                "Recommend CAM-ICU delirium screening, non-pharmacological reorientation, and RASS review."
            )
        else:
            lines.append(
                "   - Patient remained predominantly calm/comfortable near personal baseline. "
                "Continue routine non-verbal pain surveillance and standard nursing care."
            )
        lines.append(
            "========================================================================"
        )
        return "\n".join(lines)


# Module-level default singleton & clean functional API
_default_db_lock = threading.Lock()
_default_db: Optional[DatabaseManager] = None


def get_db(db_path: str = DEFAULT_DB_PATH) -> DatabaseManager:
    """Return the shared DatabaseManager singleton, initializing it on first access."""
    global _default_db
    with _default_db_lock:
        if _default_db is None:
            _default_db = DatabaseManager(db_path=db_path)
        return _default_db


def get_patient_context(bed_id: str) -> Optional[Dict[str, Any]]:
    """Fetch patient surgical history, allergies, and analgesic orders for a bed."""
    return get_db().get_patient_context(bed_id=bed_id)


def upsert_patient_profile(
    bed_id: str,
    patient_name: str,
    age: int,
    surgical_history: str,
    allergies: str,
    active_analgesic_order: str,
) -> Dict[str, Any]:
    """Create or update a patient profile using the default database manager."""
    return get_db().upsert_patient_profile(
        bed_id=bed_id,
        patient_name=patient_name,
        age=age,
        surgical_history=surgical_history,
        allergies=allergies,
        active_analgesic_order=active_analgesic_order,
    )


def insert_telemetry(
    bed_id: str,
    pain_score: float,
    distress_type: str,
    suspected_zone: str,
    zone_confidence: float,
    rass_level: str,
    brow_furrow: float,
    eye_squeeze: float,
    lip_raise: float,
    body_agitation: float,
    timestamp: Optional[str] = None,
) -> int:
    """Insert a 1-second telemetry snapshot using the default database manager."""
    return get_db().insert_telemetry(
        bed_id=bed_id,
        pain_score=pain_score,
        distress_type=distress_type,
        suspected_zone=suspected_zone,
        zone_confidence=zone_confidence,
        rass_level=rass_level,
        brow_furrow=brow_furrow,
        eye_squeeze=eye_squeeze,
        lip_raise=lip_raise,
        body_agitation=body_agitation,
        timestamp=timestamp,
    )


def log_medication(
    bed_id: str,
    drug_name: str,
    dosage: str,
    current_pain: float,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Record analgesic administration using the default database manager."""
    return get_db().log_medication(
        bed_id=bed_id,
        drug_name=drug_name,
        dosage=dosage,
        current_pain=current_pain,
        timestamp=timestamp,
    )


def evaluate_medication_efficacy(
    bed_id: str,
    current_pain: float,
) -> Optional[Dict[str, Any]]:
    """Evaluate latest analgesic efficacy against current_pain using default DB."""
    return get_db().evaluate_medication_efficacy(bed_id=bed_id, current_pain=current_pain)


def insert_alert(
    bed_id: str,
    severity: str,
    suspected_zone: str,
    trigger_reason: str,
    timestamp: Optional[str] = None,
) -> int:
    """Persist a clinical alert using the default database manager."""
    return get_db().insert_alert(
        bed_id=bed_id,
        severity=severity,
        suspected_zone=suspected_zone,
        trigger_reason=trigger_reason,
        timestamp=timestamp,
    )


def acknowledge_alert(alert_id: int) -> bool:
    """Acknowledge a clinical alert using the default database manager."""
    return get_db().acknowledge_alert(alert_id=alert_id)


def get_history(bed_id: str, limit: int = 100) -> Dict[str, Any]:
    """Fetch recent telemetry and medication markers using the default database manager."""
    return get_db().get_history(bed_id=bed_id, limit=limit)


def get_latest_telemetry(bed_id: str) -> Optional[Dict[str, Any]]:
    """Fetch latest telemetry row for a bed using the default database manager."""
    return get_db().get_latest_telemetry(bed_id=bed_id)


def get_latest_medication(bed_id: str) -> Optional[Dict[str, Any]]:
    """Fetch latest medication row for a bed using the default database manager."""
    return get_db().get_latest_medication(bed_id=bed_id)


def get_shift_context_data(bed_id: str, shift_hours: int = 12) -> Dict[str, Any]:
    """Fetch structured shift logs and patient profile using the default database manager."""
    return get_db().get_shift_context_data(bed_id=bed_id, shift_hours=shift_hours)


def generate_shift_handoff_report(bed_id: str, shift_hours: int = 12) -> str:
    """Generate a deterministic clinical EMR handoff report using the default DB."""
    return get_db().generate_shift_handoff_report(bed_id=bed_id, shift_hours=shift_hours)

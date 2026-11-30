# Silent Voice AI

An offline-capable, real-time 3D spatial computer vision and clinical telemetry system for ICU patient pain & distress monitoring.

## Overview

Silent Voice AI combines edge computer vision (MediaPipe FaceLandmarker & PoseLandmarker), a FastAPI WebSocket backend, SQLite clinical audit persistence, an optional local Ollama LLM agent (`llama3.2:3b`), and a 3D anatomical frontend to detect, localize, and log patient pain and agitation without storing raw video frames.

### Key Components

- **Edge Vision Pipeline (`vision_engine.py`)**:
  - Uses MediaPipe Tasks (`FaceLandmarker` with 52 facial blendshapes & 3D head pose, and `PoseLandmarker` using `pose_world_landmarks` in 3D meters).
  - Tracks 7 upper & lower anatomical zones: `HEAD_CRANIAL`, `LEFT_SHOULDER`, `RIGHT_SHOULDER`, `CHEST_THORACIC`, `ABDOMEN`, `LEFT_LOWER_LIMB`, and `RIGHT_LOWER_LIMB`.
  - Discards raw BGR/RGB video frames immediately for privacy compliance, streaming only landmarks and kinematic metrics over WebSocket (`/ws/edge`).
- **Backend & Clinical Scoring (`backend.py`)**:
  - FastAPI + Uvicorn server running on `0.0.0.0:8000` for offline LAN/hotspot connectivity.
  - Maintains a 3-second sliding window (`75` frames) per bed to compute `pain_score` (`0.0–10.0`), `distress_type`, `sedation_rass`, and 7-zone `suspected_location`.
  - Spawns non-blocking background queries to local Ollama (`http://localhost:11434/api/generate`, model `llama3.2:3b`) when sustained pain (`>= 6.0` for `>= 4.0s`) occurs, and generates EMR handoff notes via `GET /api/shift-report/{bed_id}` with deterministic offline fallback.
- **SQLite Persistence (`database.py`)**:
  - Thread-safe WAL-mode SQLite database (`icu_telemetry.db`) storing `telemetry_logs`, `medication_events`, `clinical_alerts`, and `patient_profiles` (auto-seeded with a default profile for `ICU-BED-04`).
- **3D Web Dashboard (`frontend/` & `dashboard.html`)**:
  - Interactive 3D anatomical visualization (`three.min.js`, `GLTFLoader.js`, `anatomy-male.glb`) and live WebSocket telemetry client (`/ws/dashboard`).
  - *Model attribution*: BodyParts3D (c) DBCLS, CC BY 4.0, via open-anatomy-3d.

## Project Structure

```text
.
├── backend.py                  # FastAPI server, scoring engine, WebSockets, Ollama integration
├── vision_engine.py            # MediaPipe FaceLandmarker & PoseLandmarker edge pipeline
├── database.py                 # Thread-safe SQLite persistence & clinical audit layer
├── dashboard.html              # Legacy/standalone dashboard view
├── requirements.txt            # Python dependencies
├── face_landmarker.task        # MediaPipe FaceLandmarker model
├── pose_landmarker_lite.task   # MediaPipe PoseLandmarker model
└── frontend/                   # 3D anatomical dashboard (HTML/CSS/JS + Three.js & MediaPipe assets)
```

## Setup & Running Locally

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the backend server

```bash
python backend.py
```

The server listens on `http://0.0.0.0:8000`.

### 4. Start the edge vision pipeline (optional, for live camera input)

```bash
python vision_engine.py
```

### 5. (Optional) Local LLM Clinical Agent

To enable AI-generated clinical recommendations and shift handoff reports, run [Ollama](https://ollama.com/) locally with `llama3.2:3b`:

```bash
ollama run llama3.2:3b
```

If Ollama is not running, the backend automatically falls back to deterministic offline clinical summaries.

## API & WebSocket Endpoints

- `GET /api/health` — Service health check
- `GET /api/patient/{bed_id}` — Patient profile and active orders
- `GET /api/history/{bed_id}` — Historical telemetry, medications, and alerts
- `GET /api/body-stats/{bed_id}` — 7-zone anatomical pain statistics
- `GET /api/shift-report/{bed_id}` — Synthesized EMR shift handoff report
- `POST /api/medication` — Log analgesic administration
- `POST /api/calibrate` — Trigger baseline calibration
- `POST /api/alerts/{alert_id}/acknowledge` — Acknowledge a clinical alert
- `WS /ws/edge` — Edge vision telemetry ingestion
- `WS /ws/dashboard` — Real-time dashboard broadcast stream

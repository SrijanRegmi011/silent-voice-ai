import {
  FaceLandmarker,
  FilesetResolver,
  PoseLandmarker,
} from './vendor/mediapipe/vision_bundle.mjs';

const ANATOMICAL_ZONES = [
  'HEAD_CRANIAL',
  'LEFT_SHOULDER',
  'RIGHT_SHOULDER',
  'CHEST_THORACIC',
  'ABDOMEN',
  'LEFT_LOWER_LIMB',
  'RIGHT_LOWER_LIMB',
];

const SAMPLED_FACE_INDICES = [
  10, 338, 297, 284, 389, 454, 361, 397,
  152, 172, 132, 234, 162, 54, 67, 109,
  70, 63, 105, 66, 55,
  300, 293, 334, 296, 285,
  33, 160, 159, 133, 145, 144,
  362, 385, 386, 263, 374, 373,
  168, 6, 197, 195, 4, 2,
  61, 40, 37, 0, 267, 270, 291, 321,
  314, 17, 84, 181, 78, 13, 308, 14,
];

function clip01(v) {
  return Math.max(0, Math.min(1, v));
}

function median(arr) {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function dist3(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

function isVis(lm, thresh = 0.35) {
  if (!lm) return false;
  const v = lm.visibility !== undefined ? lm.visibility : 1.0;
  const p = lm.presence !== undefined ? lm.presence : 1.0;
  return v >= thresh && p >= thresh;
}

class BrowserVisionClient {
  constructor() {
    this.running = false;
    this.facingMode = 'user';
    this.bedId = 'ICU-BED-04';
    this.stream = null;
    this.video = null;
    this.ws = null;
    this.faceLandmarker = null;
    this.poseLandmarker = null;
    this.rafId = null;
    this.lastProcessMs = 0;
    this.lastVideoTsMs = 0;

    // 5-second neutral blendshape calibration state
    this.calibActive = false;
    this.calibStartMs = 0;
    this.calibSamples = [];
    this.baseline = {
      browOffset: 0,
      eyeOffset: 0,
      lipOffset: 0,
      eyeOpenBaseline: 1.0,
      calibrated: false,
    };

    // 3D world pose velocity state
    this.prevJoints = null;
    this.prevTimeSec = null;

    this.onStateChange = null;
  }

  setBedId(id) {
    if (id) this.bedId = id;
  }

  startCalibration() {
    this.calibActive = true;
    this.calibStartMs = performance.now();
    this.calibSamples = [];
  }

  async ensureModels() {
    if (this.faceLandmarker && this.poseLandmarker) return;
    const vision = await FilesetResolver.forVisionTasks('./vendor/mediapipe/wasm');
    this.faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: './models/face_landmarker.task' },
      runningMode: 'VIDEO',
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    this.poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: './models/pose_landmarker_lite.task' },
      runningMode: 'VIDEO',
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
  }

  connectEdgeWs() {
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const isHttps = location.protocol === 'https:';
    const wsProto = isHttps ? 'wss:' : 'ws:';
    const hostPort = location.host || 'localhost:8000';
    const url = `${wsProto}//${hostPort}/ws/edge`;

    this.ws = new WebSocket(url);
    this.ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg && String(msg.command || '').toUpperCase() === 'CALIBRATE') {
          this.startCalibration();
        }
      } catch (_e) {
        if (String(ev.data).trim().toUpperCase() === 'CALIBRATE') {
          this.startCalibration();
        }
      }
    };
    this.ws.onclose = () => {
      if (this.running) {
        setTimeout(() => this.connectEdgeWs(), 1500);
      }
    };
    this.ws.onerror = () => {
      try { this.ws.close(); } catch (_e) {}
    };
  }

  async start(facingMode) {
    if (facingMode) this.facingMode = facingMode;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Browser camera API unavailable (HTTPS or localhost required).');
    }

    if (this.onStateChange) this.onStateChange({ status: 'loading' });
    await this.ensureModels();

    this.stopMediaOnly();
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: {
        facingMode: { ideal: this.facingMode },
        width: { ideal: 640 },
        height: { ideal: 480 },
      },
      audio: false,
    });

    if (!this.video) {
      this.video = document.createElement('video');
      this.video.playsInline = true;
      this.video.muted = true;
    }
    this.video.srcObject = this.stream;
    await this.video.play();

    this.running = true;
    this.prevJoints = null;
    this.prevTimeSec = null;
    this.connectEdgeWs();

    if (this.onStateChange) this.onStateChange({ status: 'running', facing: this.facingMode });
    this.loop();
  }

  async flipCamera() {
    this.facingMode = this.facingMode === 'user' ? 'environment' : 'user';
    if (this.running) {
      await this.start(this.facingMode);
    }
  }

  stopMediaOnly() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.video) {
      this.video.srcObject = null;
    }
  }

  stop() {
    this.running = false;
    this.stopMediaOnly();
    if (this.ws) {
      try { this.ws.close(); } catch (_e) {}
      this.ws = null;
    }
    this.drawMeshCanvas([], false, 0);
    if (this.onStateChange) this.onStateChange({ status: 'stopped' });
  }

  extractFace(faceResult) {
    const hasFace = Boolean(
      faceResult && faceResult.faceLandmarks && faceResult.faceLandmarks.length > 0
    );
    if (!hasFace) {
      return {
        detected: false,
        aus: {
          brow_furrow: 0,
          eye_squeeze: 0,
          eye_openness: 1.0,
          lip_raise: 0,
          jaw_open: 0,
          mouth_open_ratio: 0,
        },
        wireframe: [],
      };
    }

    const bsMap = {};
    if (faceResult.faceBlendshapes && faceResult.faceBlendshapes.length > 0) {
      for (const cat of faceResult.faceBlendshapes[0].categories || []) {
        bsMap[cat.categoryName] = Number(cat.score || 0);
      }
    }
    const bs = (k) => bsMap[k] || 0;

    const rawBrow = clip01(0.40 * bs('browDownLeft') + 0.40 * bs('browDownRight') + 0.25 * bs('browInnerUp'));
    const rawEye = clip01(
      0.30 * bs('eyeSquintLeft') +
      0.30 * bs('eyeSquintRight') +
      0.25 * bs('cheekSquintLeft') +
      0.25 * bs('cheekSquintRight')
    );
    const rawLip = clip01(
      0.35 * bs('noseSneerLeft') +
      0.35 * bs('noseSneerRight') +
      0.20 * bs('mouthUpperUpLeft') +
      0.20 * bs('mouthUpperUpRight')
    );
    const blinkAvg = 0.5 * (bs('eyeBlinkLeft') + bs('eyeBlinkRight'));
    const wideAvg = 0.5 * (bs('eyeWideLeft') + bs('eyeWideRight'));
    const rawOpen = Math.max(0, Math.min(2.0, 1.0 - blinkAvg + wideAvg));
    const jawOpen = clip01(bs('jawOpen'));

    if (this.calibActive) {
      this.calibSamples.push({ rawBrow, rawEye, rawLip, rawOpen });
      if (performance.now() - this.calibStartMs >= 5000) {
        this.calibActive = false;
        if (this.calibSamples.length >= 5) {
          this.baseline.browOffset = median(this.calibSamples.map((s) => s.rawBrow));
          this.baseline.eyeOffset = median(this.calibSamples.map((s) => s.rawEye));
          this.baseline.lipOffset = median(this.calibSamples.map((s) => s.rawLip));
          this.baseline.eyeOpenBaseline = Math.max(0.4, median(this.calibSamples.map((s) => s.rawOpen)));
          this.baseline.calibrated = true;
        }
        this.calibSamples = [];
      }
    }

    let brow = clip01((rawBrow - this.baseline.browOffset) / Math.max(1 - this.baseline.browOffset, 0.25));
    let eye = clip01((rawEye - this.baseline.eyeOffset) / Math.max(1 - this.baseline.eyeOffset, 0.25));
    let lip = clip01((rawLip - this.baseline.lipOffset) / Math.max(1 - this.baseline.lipOffset, 0.25));
    const openness = Math.max(0, Math.min(2.0, rawOpen / Math.max(this.baseline.eyeOpenBaseline, 0.3)));

    if (jawOpen > 0.45) {
      const ex = clip01((jawOpen - 0.45) / 0.55);
      lip = clip01((lip - 0.60 * ex) * (1 - 0.45 * ex));
      brow = clip01(brow * (1 - 0.30 * ex));
      eye = clip01(eye * (1 - 0.30 * ex));
    }

    const lms = faceResult.faceLandmarks[0];
    const wireframe = [];
    for (const idx of SAMPLED_FACE_INDICES) {
      if (idx < lms.length) {
        wireframe.push([Number(lms[idx].x.toFixed(4)), Number(lms[idx].y.toFixed(4))]);
      }
    }

    return {
      detected: true,
      aus: {
        brow_furrow: Number(brow.toFixed(4)),
        eye_squeeze: Number(eye.toFixed(4)),
        eye_openness: Number(openness.toFixed(4)),
        lip_raise: Number(lip.toFixed(4)),
        jaw_open: Number(jawOpen.toFixed(4)),
        mouth_open_ratio: Number(jawOpen.toFixed(4)),
      },
      wireframe,
    };
  }

  extractPose(poseResult, nowSec, browFurrow, lipRaise) {
    const emptyZones = {};
    const emptyDists = {};
    for (const z of ANATOMICAL_ZONES) {
      emptyZones[z] = 0;
      emptyDists[z] = null;
    }

    const hasWorld = Boolean(
      poseResult && poseResult.worldLandmarks && poseResult.worldLandmarks.length > 0
    );
    if (!hasWorld) {
      this.prevJoints = null;
      this.prevTimeSec = null;
      return {
        pose_detected: false,
        body_agitation: 0,
        guarded_zone: 'NONE',
        zone_confidence: 0,
        guarding_lateral_bias: 0,
        guarding_note: 'No pose landmarks detected',
        limb_asymmetry: 0,
        avoided_side: 'NONE',
        visible_pose_landmarks: 0,
        shoulder_width_m: 0,
        torso_tilt_deg: 0,
        left_wrist_velocity: 0,
        right_wrist_velocity: 0,
        left_leg_velocity: 0,
        right_leg_velocity: 0,
        head_velocity: 0,
        torso_velocity: 0,
        limb_velocity_variance: 0,
        zone_scores: emptyZones,
        zone_distances: emptyDists,
        pose_keypoints: {},
      };
    }

    const worldLms = poseResult.worldLandmarks[0];
    const normLms = poseResult.landmarks && poseResult.landmarks.length > 0 ? poseResult.landmarks[0] : worldLms;
    const visSrc = normLms || worldLms;
    const visCount = visSrc.filter((lm) => isVis(lm, 0.35)).length;

    const kpMap = {
      nose: 0, left_shoulder: 11, right_shoulder: 12,
      left_elbow: 13, right_elbow: 14, left_wrist: 15, right_wrist: 16,
      left_hip: 23, right_hip: 24, left_knee: 25, right_knee: 26,
      left_ankle: 27, right_ankle: 28,
    };
    const poseKeypoints = {};
    if (normLms) {
      for (const [name, idx] of Object.entries(kpMap)) {
        if (idx < normLms.length && isVis(normLms[idx], 0.35)) {
          poseKeypoints[name] = [Number(normLms[idx].x.toFixed(4)), Number(normLms[idx].y.toFixed(4))];
        }
      }
    }

    if (!(isVis(visSrc[11], 0.3) && isVis(visSrc[12], 0.3))) {
      return {
        pose_detected: true,
        body_agitation: 0,
        guarded_zone: 'NONE',
        zone_confidence: 0,
        guarding_lateral_bias: 0,
        guarding_note: 'Shoulders not visible',
        limb_asymmetry: 0,
        avoided_side: 'NONE',
        visible_pose_landmarks: visCount,
        shoulder_width_m: 0,
        torso_tilt_deg: 0,
        left_wrist_velocity: 0,
        right_wrist_velocity: 0,
        left_leg_velocity: 0,
        right_leg_velocity: 0,
        head_velocity: 0,
        torso_velocity: 0,
        limb_velocity_variance: 0,
        zone_scores: emptyZones,
        zone_distances: emptyDists,
        pose_keypoints: poseKeypoints,
      };
    }

    const nose = worldLms[0];
    const lSh = worldLms[11];
    const rSh = worldLms[12];
    const shoulderWidth = dist3(lSh, rSh);
    const shMid = { x: 0.5 * (lSh.x + rSh.x), y: 0.5 * (lSh.y + rSh.y), z: 0.5 * (lSh.z + rSh.z) };
    const torsoTiltDeg = (Math.atan2(lSh.y - rSh.y, Math.abs(lSh.x - rSh.x) + 1e-5) * 180) / Math.PI;

    const chest = { x: shMid.x, y: shMid.y + 0.12, z: shMid.z };
    let hipMid;
    if (isVis(visSrc[23], 0.35) && isVis(visSrc[24], 0.35)) {
      hipMid = {
        x: 0.5 * (worldLms[23].x + worldLms[24].x),
        y: 0.5 * (worldLms[23].y + worldLms[24].y),
        z: 0.5 * (worldLms[23].z + worldLms[24].z),
      };
    } else {
      hipMid = { x: shMid.x, y: shMid.y + 0.48, z: shMid.z };
    }
    const abdomen = {
      x: 0.5 * (chest.x + hipMid.x),
      y: 0.5 * (chest.y + hipMid.y),
      z: 0.5 * (chest.z + hipMid.z),
    };

    const zones = {
      HEAD_CRANIAL: isVis(visSrc[0], 0.3) ? nose : null,
      LEFT_SHOULDER: lSh,
      RIGHT_SHOULDER: rSh,
      CHEST_THORACIC: chest,
      ABDOMEN: abdomen,
      LEFT_LOWER_LIMB: isVis(visSrc[25], 0.35) ? worldLms[25] : null,
      RIGHT_LOWER_LIMB: isVis(visSrc[26], 0.35) ? worldLms[26] : null,
    };
    const radii = {
      HEAD_CRANIAL: 0.24,
      LEFT_SHOULDER: 0.22,
      RIGHT_SHOULDER: 0.22,
      CHEST_THORACIC: 0.26,
      ABDOMEN: 0.26,
      LEFT_LOWER_LIMB: 0.26,
      RIGHT_LOWER_LIMB: 0.26,
    };

    const wrists = [];
    if (isVis(visSrc[15], 0.35)) wrists.push(worldLms[15]);
    if (isVis(visSrc[16], 0.35)) wrists.push(worldLms[16]);

    const lrVec = { x: lSh.x - rSh.x, y: lSh.y - rSh.y, z: lSh.z - rSh.z };
    const lrNorm = Math.max(1e-4, Math.sqrt(lrVec.x ** 2 + lrVec.y ** 2 + lrVec.z ** 2));
    const lrUnit = { x: lrVec.x / lrNorm, y: lrVec.y / lrNorm, z: lrVec.z / lrNorm };

    let bestZone = 'NONE';
    let bestConf = 0;
    let lateralBias = 0;
    let guardingNote = 'No active protective guarding';
    const zoneScores = { ...emptyZones };
    const zoneDists = { ...emptyDists };

    for (const wPos of wrists) {
      for (const zName of ANATOMICAL_ZONES) {
        const zCenter = zones[zName];
        if (!zCenter) continue;
        const d = dist3(wPos, zCenter);
        if (zoneDists[zName] === null || d < zoneDists[zName]) {
          zoneDists[zName] = Number(d.toFixed(4));
        }
        const r = radii[zName];
        if (d < r) {
          let conf = clip01(1 - d / r);
          conf = Math.min(0.99, Math.max(0.15, conf * 1.15));
          if (conf > zoneScores[zName]) zoneScores[zName] = Number(conf.toFixed(4));
          if (conf > bestConf) {
            bestConf = conf;
            bestZone = zName;
            const rel = { x: wPos.x - zCenter.x, y: wPos.y - zCenter.y, z: wPos.z - zCenter.z };
            const latM = rel.x * lrUnit.x + rel.y * lrUnit.y + rel.z * lrUnit.z;
            lateralBias = Math.max(-1, Math.min(1, latM / Math.max(0.1, 0.5 * shoulderWidth)));
          }
        }
      }
    }

    if (zoneDists.HEAD_CRANIAL !== null && zoneDists.HEAD_CRANIAL <= 0.10 && browFurrow < 0.25 && lipRaise < 0.25) {
      bestZone = 'NONE';
      bestConf = 0;
      zoneScores.HEAD_CRANIAL = 0;
      guardingNote = 'Normal facial touch / eye rubbing suppressed';
    } else if (bestZone !== 'NONE') {
      guardingNote = `3D guarding near ${bestZone} (${zoneDists[bestZone]}m)`;
    }

    const tracked = [0, 11, 12, 15, 16, 25, 26, 27, 28];
    const currJoints = {};
    for (const idx of tracked) {
      if (idx < worldLms.length && isVis(visSrc[idx], 0.30)) {
        currJoints[idx] = { x: worldLms[idx].x, y: worldLms[idx].y, z: worldLms[idx].z };
      }
    }

    let bodyAgitation = 0, limbAsym = 0, avoidedSide = 'NONE';
    let vLW = 0, vRW = 0, vLL = 0, vRL = 0, vHead = 0, vTorso = 0, velVar = 0;

    if (this.prevJoints && this.prevTimeSec !== null) {
      const dt = Math.max(0.01, Math.min(0.25, nowSec - this.prevTimeSec));
      const vels = {};
      for (const [idxStr, pos] of Object.entries(currJoints)) {
        const idx = Number(idxStr);
        if (this.prevJoints[idx]) {
          vels[idx] = Math.max(0, dist3(pos, this.prevJoints[idx]) / dt - 0.025);
        }
      }
      const vals = Object.values(vels);
      if (vals.length) {
        const meanV = vals.reduce((a, b) => a + b, 0) / vals.length;
        velVar = vals.reduce((a, b) => a + (b - meanV) ** 2, 0) / vals.length;
        bodyAgitation = clip01(meanV / 0.75);
      }
      vHead = vels[0] || 0;
      const tV = [11, 12].filter((i) => vels[i] !== undefined).map((i) => vels[i]);
      if (tV.length) vTorso = tV.reduce((a, b) => a + b, 0) / tV.length;
      vLW = vels[15] || 0;
      vRW = vels[16] || 0;
      const lL = [25, 27].filter((i) => vels[i] !== undefined).map((i) => vels[i]);
      const rL = [26, 28].filter((i) => vels[i] !== undefined).map((i) => vels[i]);
      if (lL.length) vLL = lL.reduce((a, b) => a + b, 0) / lL.length;
      if (rL.length) vRL = rL.reduce((a, b) => a + b, 0) / rL.length;

      const lAct = Math.max(vLW, vLL);
      const rAct = Math.max(vRW, vRL);
      if (Math.max(lAct, rAct) > 0.12) {
        limbAsym = clip01(Math.abs(lAct - rAct) / (lAct + rAct + 1e-5));
        if (limbAsym >= 0.35) avoidedSide = lAct < rAct ? 'LEFT' : 'RIGHT';
      }
    }

    this.prevJoints = currJoints;
    this.prevTimeSec = nowSec;

    return {
      pose_detected: true,
      body_agitation: Number(bodyAgitation.toFixed(4)),
      guarded_zone: bestZone,
      zone_confidence: Number(bestConf.toFixed(4)),
      guarding_lateral_bias: Number(lateralBias.toFixed(4)),
      guarding_note: guardingNote,
      limb_asymmetry: Number(limbAsym.toFixed(4)),
      avoided_side: avoidedSide,
      visible_pose_landmarks: visCount,
      shoulder_width_m: Number(shoulderWidth.toFixed(4)),
      torso_tilt_deg: Number(torsoTiltDeg.toFixed(2)),
      left_wrist_velocity: Number(vLW.toFixed(4)),
      right_wrist_velocity: Number(vRW.toFixed(4)),
      left_leg_velocity: Number(vLL.toFixed(4)),
      right_leg_velocity: Number(vRL.toFixed(4)),
      head_velocity: Number(vHead.toFixed(4)),
      torso_velocity: Number(vTorso.toFixed(4)),
      limb_velocity_variance: Number(velVar.toFixed(4)),
      zone_scores: zoneScores,
      zone_distances: zoneDists,
      pose_keypoints: poseKeypoints,
    };
  }

  drawMeshCanvas(wireframe, calibrating, remSec) {
    const canvas = document.getElementById('meshPreview');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#09111a';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    ctx.fillStyle = calibrating ? '#facc15' : '#22c55e';
    for (const pt of wireframe) {
      const x = Math.max(0, Math.min(1, pt[0])) * canvas.width;
      const y = Math.max(0, Math.min(1, pt[1])) * canvas.height;
      ctx.beginPath();
      ctx.arc(x, y, 1.8, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = calibrating ? '#facc15' : '#94a3b8';
    ctx.font = '10px system-ui';
    if (calibrating) {
      ctx.fillText(`Calibrating… ${remSec.toFixed(1)}s`, 8, 14);
    } else if (!this.running) {
      ctx.fillText('Camera stopped', 8, 14);
    } else if (!wireframe.length) {
      ctx.fillText('No face in frame', 8, 14);
    } else {
      ctx.fillText(this.baseline.calibrated ? 'Privacy Mesh · Calibrated' : 'Privacy Mesh · Active', 8, 14);
    }
  }

  loop() {
    if (!this.running) return;
    this.rafId = requestAnimationFrame(() => this.loop());

    const nowMs = performance.now();
    if (nowMs - this.lastProcessMs < 36) return;
    if (!this.video || this.video.readyState < 2) return;
    this.lastProcessMs = nowMs;

    const tsMs = Math.max(this.lastVideoTsMs + 1, Math.floor(nowMs));
    this.lastVideoTsMs = tsMs;

    const faceRes = this.faceLandmarker.detectForVideo(this.video, tsMs);
    const poseRes = this.poseLandmarker.detectForVideo(this.video, tsMs);

    const face = this.extractFace(faceRes);
    const pose = this.extractPose(poseRes, nowMs / 1000, face.aus.brow_furrow, face.aus.lip_raise);

    const remSec = this.calibActive ? Math.max(0, 5 - (nowMs - this.calibStartMs) / 1000) : 0;
    this.drawMeshCanvas(face.wireframe, this.calibActive, remSec);

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      const payload = {
        bed_id: this.bedId,
        timestamp_mono: Number((nowMs / 1000).toFixed(4)),
        face_detected: face.detected,
        pose_detected: pose.pose_detected,
        hands_detected_count: 0,
        calibrated: this.baseline.calibrated,
        calibrating: this.calibActive,
        ...face.aus,
        ...pose,
        landmarks: face.wireframe,
      };
      this.ws.send(JSON.stringify(payload));
    }
  }
}

window.SilentVoiceVision = new BrowserVisionClient();

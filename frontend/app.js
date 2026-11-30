(function () {
  /* ---------- Backend API / WebSocket Endpoints ---------- */
  var isHttp = location.protocol === 'http:' || location.protocol === 'https:';
  var hostPort = isHttp && location.host ? location.host : 'localhost:8000';
  var wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  var WS_URL = wsProto + '//' + hostPort + '/ws/dashboard';
  var API_BASE = (isHttp ? location.protocol : 'http:') + '//' + hostPort;

  /* ---------- 3D Stage (Three.js + BodyParts3D GLB) ---------- */
  var stage = document.getElementById('stage'),
    msg = document.getElementById('msg'),
    tag = document.getElementById('tag');
  var renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  stage.insertBefore(renderer.domElement, stage.firstChild);

  var scene = new THREE.Scene();
  var cam = new THREE.PerspectiveCamera(35, 1, 0.1, 60);
  var camZ = 6.4;
  cam.position.set(0, 0, camZ);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x64748b, 0.8));
  var dl = new THREE.DirectionalLight(0xffffff, 0.75);
  dl.position.set(-2.5, 3, 5);
  scene.add(dl);
  var dl2 = new THREE.DirectionalLight(0xffffff, 0.2);
  dl2.position.set(3, 1, 3);
  scene.add(dl2);

  var body = new THREE.Group();
  scene.add(body);
  var model = null,
    skinMesh = null,
    skinBox = null,
    layers = {},
    tops = [],
    cur = null,
    manualPick = false,
    lrAxisLocal = new THREE.Vector3(1, 0, 0);

  // Soft radial thermal gradient texture for realistic 3D anatomical redness
  function createThermalGlowTexture() {
    var cv = document.createElement('canvas');
    cv.width = 128;
    cv.height = 128;
    var g = cv.getContext('2d');
    var grad = g.createRadialGradient(64, 64, 2, 64, 64, 62);
    grad.addColorStop(0.0, 'rgba(255, 22, 48, 0.96)');
    grad.addColorStop(0.28, 'rgba(225, 29, 72, 0.68)');
    grad.addColorStop(0.58, 'rgba(225, 29, 72, 0.28)');
    grad.addColorStop(1.0, 'rgba(225, 29, 72, 0.0)');
    g.fillStyle = grad;
    g.fillRect(0, 0, 128, 128);
    var tex = new THREE.CanvasTexture(cv);
    tex.needsUpdate = true;
    return tex;
  }
  var glowTexture = createThermalGlowTexture();

  var ZONE_NAMES = [
    'HEAD_CRANIAL',
    'LEFT_SHOULDER',
    'RIGHT_SHOULDER',
    'CHEST_THORACIC',
    'ABDOMEN',
    'LEFT_LOWER_LIMB',
    'RIGHT_LOWER_LIMB',
  ];
  var zoneVisuals = {};
  var primaryPainPos = new THREE.Vector3();
  var hasPrimaryPainPos = false;
  var currentAgitation = 0.0;
  var currentLateralBias = 0.0;
  var targetLateralBias = 0.0;

  ZONE_NAMES.forEach(function (z) {
    var matSpr = new THREE.SpriteMaterial({
      map: glowTexture,
      transparent: true,
      opacity: 0.0,
      depthTest: false,
      depthWrite: false,
    });
    var spr = new THREE.Sprite(matSpr);
    spr.visible = false;
    spr.renderOrder = 18;
    body.add(spr);
    zoneVisuals[z] = {
      current: 0.0,
      target: 0.0,
      basePos: new THREE.Vector3(),
      posReady: false,
      sprite: spr,
      spriteMat: matSpr,
      meshes: [],
    };
  });

  // Primary focus ring & soft pulsing core on the #1 localized pain site
  var painGroup = new THREE.Group();
  painGroup.visible = false;
  var painCoreMat = new THREE.MeshBasicMaterial({
    color: 0xff1e38,
    transparent: true,
    opacity: 0.9,
    depthTest: false,
  });
  var painRingMat = new THREE.MeshBasicMaterial({
    color: 0xff2a44,
    transparent: true,
    opacity: 0.88,
    side: THREE.DoubleSide,
    depthTest: false,
  });
  var painCore = new THREE.Mesh(new THREE.SphereGeometry(0.075, 24, 24), painCoreMat);
  var painRing = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.018, 16, 48), painRingMat);
  painCore.renderOrder = 22;
  painRing.renderOrder = 23;
  painGroup.add(painCore, painRing);
  body.add(painGroup);

  function resize() {
    var w = stage.clientWidth,
      h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h);
    cam.aspect = w / h;
    cam.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(stage);
  resize();

  function skinMat() {
    return new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      vertexShader:
        'varying vec3 vN;varying vec3 vV;void main(){vN=normalize(normalMatrix*normal);vec4 mv=modelViewMatrix*vec4(position,1.0);vV=-mv.xyz;gl_Position=projectionMatrix*mv;}',
      fragmentShader:
        'varying vec3 vN;varying vec3 vV;void main(){gl_FragColor=vec4(0.580,0.639,0.722,0.20);}',
    });
  }
  function mat(color, op, sh) {
    return new THREE.MeshPhongMaterial({
      color: color,
      transparent: op < 1,
      opacity: op,
      shininess: sh || 35,
      side: THREE.DoubleSide,
    });
  }
  function organColor(n) {
    if (/heart/.test(n)) return mat(0xc2403a, 1);
    if (/lung|bronch|trachea/.test(n)) return mat(0xe9aaa6, 0.55);
    if (/liver/.test(n)) return mat(0x8a4b2f, 0.9);
    if (/brain|cerebell|stem/.test(n)) return mat(0xe5b8b0, 0.9);
    if (/kidney|spleen|adrenal/.test(n)) return mat(0x9a3b3b, 0.9);
    return mat(0xdcb5a2, 0.85);
  }
  function muscleMat(n) {
    if (/tendon|aponeur|fascia|retinac|ligament|linea/.test(n))
      return new THREE.MeshPhongMaterial({
        color: 0xe6d5bd,
        shininess: 25,
        specular: 0x222222,
        side: THREE.DoubleSide,
      });
    var s = 0;
    for (var i = 0; i < n.length; i++) s = (s * 31 + n.charCodeAt(i)) % 97;
    var v = s / 97;
    return new THREE.MeshPhongMaterial({
      color: new THREE.Color().setHSL(0.015 + 0.012 * v, 0.5, 0.36 + 0.1 * v),
      shininess: 28,
      specular: 0x2a1a18,
      side: THREE.DoubleSide,
    });
  }
  function pretty(n) {
    var s = n.replace(/_l$/, ' (L)').replace(/_r$/, ' (R)').replace(/_/g, ' ');
    return s.charAt(0).toUpperCase() + s.slice(1);
  }

  var LAY = [
    ['skin', 1],
    ['skeleton', 1],
    ['organs', 0],
    ['muscles', 0],
    ['vessels', 0],
    ['nerves', 0],
  ];

  var loader = new THREE.GLTFLoader();
  loader.setMeshoptDecoder(MeshoptDecoder);
  loader.load(
    'models/anatomy-male.glb',
    onLoad,
    function (e) {
      if (e && e.total)
        msg.textContent =
          'Loading anatomy model… ' + Math.round((e.loaded / e.total) * 100) + '%';
    },
    function (e) {
      msg.textContent = 'Could not load model: ' + ((e && e.message) || e);
    }
  );

  function box(n) {
    var obj = model.getObjectByName(n);
    return obj ? new THREE.Box3().setFromObject(obj) : new THREE.Box3();
  }
  function ctr(n) {
    return box(n).getCenter(new THREE.Vector3());
  }

  function onLoad(gltf) {
    model = new THREE.Group();
    model.add(gltf.scene);
    body.add(model);
    LAY.forEach(function (L) {
      var g = gltf.scene.getObjectByName(L[0]);
      layers[L[0]] = g;
      if (g) g.visible = !!L[1];
    });
    gltf.scene.traverse(function (o) {
      if (o.isMesh) o.frustumCulled = false;
    });
    ['skeleton', 'organs', 'muscles', 'vessels', 'nerves'].forEach(function (ln) {
      var g = layers[ln];
      if (!g) return;
      g.children.forEach(function (c) {
        c.userData.label = pretty(c.name);
        c.userData.layer = ln;
        tops.push(c);
        c.traverse(function (m) {
          if (!m.isMesh) return;
          m.material =
            ln === 'skeleton'
              ? mat(0xefece6, 1, 18)
              : ln === 'organs'
              ? organColor(c.name)
              : ln === 'muscles'
              ? muscleMat(c.name)
              : ln === 'vessels'
              ? mat(/vein|vena/.test(c.name) ? 0x3c6fb4 : 0xc92f2f, 1)
              : mat(0xe8d36a, 1);
          m.userData.top = c;
        });
      });
    });
    if (layers.skin) {
      layers.skin.traverse(function (m) {
        if (m.isMesh) {
          m.material = skinMat();
          m.renderOrder = 5;
          skinMesh = m;
        }
      });
      var sk = new THREE.Box3().setFromObject(layers.skin),
        sz = sk.getSize(new THREE.Vector3());
      model.scale.setScalar(3.5 / sz.y);
      model.updateMatrixWorld(true);
      if (ctr('sternum').z - ctr('spine_thoracic').z < 0) {
        model.rotation.y = Math.PI;
        model.updateMatrixWorld(true);
      }
      var c = new THREE.Box3().setFromObject(layers.skin).getCenter(new THREE.Vector3());
      model.position.sub(c);
      model.updateMatrixWorld(true);
      body.updateMatrixWorld(true);
      skinBox = new THREE.Box3().setFromObject(layers.skin);
      initZoneAnchors();
    }
    msg.style.display = 'none';
    if (bed) applyBed(bed);
  }

  var ray = new THREE.Raycaster();
  var rotY = 0,
    target = null,
    vel = 0,
    drag = false,
    moved = 0,
    lx = 0,
    zoom = camZ,
    spin = false;

  function faceTo(a) {
    var d = (((a - rotY) % (2 * Math.PI)) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    target = rotY + d;
    vel = 0;
  }
  var bF = document.getElementById('bF'),
    bB = document.getElementById('bB'),
    bSpin = document.getElementById('bSpin');
  bF.onclick = function () {
    spin = false;
    bSpin.classList.remove('on');
    faceTo(0);
  };
  bB.onclick = function () {
    spin = false;
    bSpin.classList.remove('on');
    faceTo(Math.PI);
  };
  document.getElementById('bUndo').onclick = function () {
    spin = false;
    bSpin.classList.remove('on');
    zoom = camZ;
    manualPick = false;
    clearSel();
    faceTo(0);
    if (bed) highlightPainZone(bed);
  };
  bSpin.onclick = function () {
    spin = !spin;
    bSpin.classList.toggle('on', spin);
    target = null;
  };
  var el = renderer.domElement;
  el.addEventListener('pointerdown', function (e) {
    drag = true;
    moved = 0;
    lx = e.clientX;
    target = null;
    el.setPointerCapture(e.pointerId);
  });
  el.addEventListener('pointermove', function (e) {
    if (!drag) return;
    var dx = e.clientX - lx;
    lx = e.clientX;
    moved += Math.abs(dx);
    rotY += dx * 0.01;
    vel = dx * 0.01;
  });
  el.addEventListener('pointerup', function (e) {
    drag = false;
    if (moved < 5) pick(e);
  });
  el.addEventListener(
    'wheel',
    function (e) {
      e.preventDefault();
      zoom = Math.min(8, Math.max(3.2, zoom + e.deltaY * 0.005));
    },
    { passive: false }
  );

  function setEm(top, on, hexColor, emissiveHex) {
    top.traverse(function (m) {
      if (m.isMesh && m.material && m.material.color) {
        if (m.userData.oc === undefined) m.userData.oc = m.material.color.getHex();
        m.material.color.setHex(on ? hexColor || 0x0284c7 : m.userData.oc);
        if (m.material.emissive) {
          m.material.emissive.setHex(on ? emissiveHex || 0x000000 : 0x000000);
        }
      }
    });
  }
  function clearPainHighlights() {
    painHighlights.forEach(function (t) {
      setEm(t, false);
    });
    painHighlights = [];
    painGroup.visible = false;
    tag.classList.remove('pain-tag');
  }
  function clearSel() {
    if (cur) setEm(cur, false);
    cur = null;
    tag.style.display = 'none';
    tag.classList.remove('pain-tag');
  }
  function showTag(t, s, isPain) {
    tag.innerHTML = t + '<small>' + s + '</small>';
    tag.classList.toggle('pain-tag', Boolean(isPain));
    tag.style.display = 'block';
  }
  function region(p) {
    var b = new THREE.Box3().setFromObject(skinMesh),
      h = (p.y - b.min.y) / (b.max.y - b.min.y),
      ax = Math.abs(p.x) / (b.max.x - b.min.x);
    if (h > 0.86) return 'Head';
    if (h > 0.8) return 'Neck';
    if (h > 0.68) return ax > 0.3 ? 'Shoulder / upper arm' : 'Chest';
    if (h > 0.55) return ax > 0.3 ? 'Arm' : 'Abdomen';
    if (h > 0.47) return ax > 0.3 ? 'Forearm / hand' : 'Pelvis / hip';
    return 'Leg';
  }
  var mouse = new THREE.Vector2();
  function pick(e) {
    if (!model) return;
    var r = el.getBoundingClientRect();
    mouse.set(
      ((e.clientX - r.left) / r.width) * 2 - 1,
      -((e.clientY - r.top) / r.height) * 2 + 1
    );
    ray.setFromCamera(mouse, cam);
    var objs = [];
    tops.forEach(function (t) {
      if (layers[t.userData.layer].visible)
        t.traverse(function (m) {
          if (m.isMesh) objs.push(m);
        });
    });
    var h = ray.intersectObjects(objs, false)[0],
      sh = layers.skin.visible ? ray.intersectObject(skinMesh, false)[0] : null;
    if (cur) setEm(cur, false);
    cur = null;
    if (h) {
      manualPick = true;
      cur = h.object.userData.top;
      setEm(cur, true, 0x0284c7, 0x0369a1);
      showTag(cur.userData.label, cur.userData.layer, false);
    } else if (sh) {
      manualPick = true;
      showTag(region(sh.point), 'skin surface', false);
    } else {
      manualPick = false;
      tag.style.display = 'none';
      tag.classList.remove('pain-tag');
    }
  }

  /* Map backend 7-zone enum to exact GLB anchor nodes & skeleton meshes */
  function zoneTargetSpecs(zone) {
    switch (zone) {
      case 'HEAD_CRANIAL':
        return { label: 'Head / Cranial', anchor: 'skull', h: 0.91, xNorm: 0.0, zOff: 0.14, size: 0.65, re: /^(skull|mandible|spine_cervical)$/i };
      case 'LEFT_SHOULDER':
        return { label: 'Left Shoulder', anchor: 'humerus_l', h: 0.77, xNorm: 0.55, zOff: 0.05, size: 0.62, re: /^(clavicle_l|scapula_l|humerus_l)$/i };
      case 'RIGHT_SHOULDER':
        return { label: 'Right Shoulder', anchor: 'humerus_r', h: 0.77, xNorm: -0.55, zOff: 0.05, size: 0.62, re: /^(clavicle_r|scapula_r|humerus_r)$/i };
      case 'CHEST_THORACIC':
        return { label: 'Chest / Thoracic', anchor: 'sternum', h: 0.71, xNorm: 0.0, zOff: 0.08, size: 0.85, re: /^(sternum|ribs_l|ribs_r|spine_thoracic)$/i };
      case 'ABDOMEN':
        return { label: 'Abdomen', anchor: 'abdominal_muscles', h: 0.58, xNorm: 0.0, zOff: 0.12, size: 0.82, re: /^(spine_lumbar|ribs_l|ribs_r)$/i };
      case 'LEFT_LOWER_LIMB':
        return { label: 'Left Lower Limb', anchor: 'patella_l', h: 0.28, xNorm: 0.22, zOff: 0.06, size: 0.64, re: /^(femur_l|patella_l|lower_leg_l)$/i };
      case 'RIGHT_LOWER_LIMB':
        return { label: 'Right Lower Limb', anchor: 'patella_r', h: 0.28, xNorm: -0.22, zOff: 0.06, size: 0.64, re: /^(femur_r|patella_r|lower_leg_r)$/i };
      default:
        return null;
    }
  }

  function initZoneAnchors() {
    if (!model || !skinBox) return;
    body.updateMatrixWorld(true);

    // Determine patient's left-right unit axis in body local space
    var clL = model.getObjectByName('clavicle_l');
    var clR = model.getObjectByName('clavicle_r');
    if (clL && clR) {
      var pL = body.worldToLocal(new THREE.Box3().setFromObject(clL).getCenter(new THREE.Vector3()));
      var pR = body.worldToLocal(new THREE.Box3().setFromObject(clR).getCenter(new THREE.Vector3()));
      lrAxisLocal.subVectors(pL, pR).normalize();
    }

    var size = skinBox.getSize(new THREE.Vector3());
    var center = skinBox.getCenter(new THREE.Vector3());

    ZONE_NAMES.forEach(function (z) {
      var spec = zoneTargetSpecs(z);
      var zv = zoneVisuals[z];
      var anchorObj = spec && spec.anchor ? model.getObjectByName(spec.anchor) : null;
      if (anchorObj) {
        var worldPos = new THREE.Box3().setFromObject(anchorObj).getCenter(new THREE.Vector3());
        zv.basePos.copy(body.worldToLocal(worldPos));
        zv.basePos.z += 0.06;
      } else {
        zv.basePos.set(
          center.x + spec.xNorm * (size.x * 0.5),
          skinBox.min.y + spec.h * size.y,
          center.z + spec.zOff
        );
      }
      zv.posReady = true;
      zv.sprite.position.copy(zv.basePos);
      zv.meshes = [];
      tops.forEach(function (t) {
        if (t.userData.layer === 'skeleton' && spec.re.test(t.name || '')) {
          zv.meshes.push(t);
        }
      });
    });
  }

  function clearPainHighlights() {
    ZONE_NAMES.forEach(function (z) {
      zoneVisuals[z].target = 0.0;
    });
    hasPrimaryPainPos = false;
    tag.classList.remove('pain-tag');
  }

  function highlightPainZone(b) {
    if (!model || !skinBox) return;
    var zone = b.activeZone || 'NONE';
    var bs = b.bodyStats || {};
    var zs = bs.zone_scores || {};
    var zd = bs.zone_distances_m || {};
    var score = Number(b.score || 0);

    currentAgitation = Number(bs.body_agitation || 0);
    targetLateralBias =
      bs.guarding_lateral_bias !== undefined
        ? Number(bs.guarding_lateral_bias || 0)
        : Number(b.lateralBias || 0);

    // 1) Compute continuous multi-zone redness targets from 3D guarding, distances, & asymmetry
    ZONE_NAMES.forEach(function (z) {
      var tVal = Number(zs[z] || 0);
      var distM = zd[z];
      if (distM !== null && distM !== undefined) {
        // Smooth proximity bloom starting at 0.38m
        var prox = Math.max(0, Math.min(1, 1.0 - Number(distM) / 0.38));
        tVal = Math.max(tVal, prox * 0.85);
      }
      zoneVisuals[z].target = Math.max(0, Math.min(1, tVal));
    });

    // Unilateral limb avoidance redness boost
    var asym = Number(bs.limb_asymmetry || 0);
    if (asym >= 0.30 && (bs.avoided_side === 'LEFT' || bs.avoided_side === 'RIGHT')) {
      var sidePrefix = bs.avoided_side === 'LEFT' ? 'LEFT_' : 'RIGHT_';
      zoneVisuals[sidePrefix + 'SHOULDER'].target = Math.max(
        zoneVisuals[sidePrefix + 'SHOULDER'].target,
        asym * 0.65
      );
      zoneVisuals[sidePrefix + 'LOWER_LIMB'].target = Math.max(
        zoneVisuals[sidePrefix + 'LOWER_LIMB'].target,
        asym * 0.55
      );
    }

    // Subtle lateral shoulder warmth when leaning significantly (> 7 deg) during distress
    var tilt = Number(bs.torso_tilt_deg || 0);
    if (Math.abs(tilt) > 7.0 && score >= 2.5) {
      var tiltFrac = Math.min(0.45, (Math.abs(tilt) - 7.0) / 25.0);
      var tiltZone = tilt > 0 ? 'LEFT_SHOULDER' : 'RIGHT_SHOULDER';
      zoneVisuals[tiltZone].target = Math.max(zoneVisuals[tiltZone].target, tiltFrac);
    }

    // 2) Boost & focus primary localized zone
    var spec = zoneTargetSpecs(zone);
    if (spec) {
      var primaryBoost = Math.max(
        zoneVisuals[zone].target,
        Math.min(1.0, Math.max(0.38, score / 8.5))
      );
      zoneVisuals[zone].target = primaryBoost;

      var zv = zoneVisuals[zone];
      if (zv.posReady) {
        primaryPainPos.copy(zv.basePos);
        if (zone === 'CHEST_THORACIC' || zone === 'ABDOMEN') {
          primaryPainPos.addScaledVector(lrAxisLocal, targetLateralBias * 0.16);
        }
        hasPrimaryPainPos = true;
      }

      if (!manualPick) {
        showTag('PAIN SITE: ' + spec.label, (b.conf || 0) + '% · ' + (b.site || '3D guarding'), true);
      }
    } else {
      hasPrimaryPainPos = false;
      if (!manualPick) {
        tag.style.display = 'none';
        tag.classList.remove('pain-tag');
      }
    }
  }

  /* ---------- Dashboard & Live Backend State ---------- */
  var $ = function (i) {
    return document.getElementById(i);
  };

  var beds = (window.BEDS || []).map(function (b) {
    return Object.assign(
      {
        activeZone: 'NONE',
        isLive: false,
        activeAlertId: null,
        patientCtx: null,
        bodyStats: null,
        scoreHistory: [b.score],
        lastRassLogTs: 0,
      },
      b
    );
  });
  var bedsEl = $('beds');
  var bed = beds.find(function (b) { return b.id === 'ICU-BED-04'; }) || beds[0];

  function renderBedTabs() {
    bedsEl.innerHTML = '';
    beds.forEach(function (b, i) {
      var d = document.createElement('button');
      d.className = 'bed ' + b.level + (b === bed ? ' on' : '');
      d.innerHTML = '<span class="id">' + b.id + '</span><i>' + b.status + '</i>';
      d.onclick = function () {
        selectBed(i);
      };
      bedsEl.appendChild(d);
    });
  }

  function findOrCreateBed(bedId) {
    for (var i = 0; i < beds.length; i++) {
      if (beds[i].id === bedId) return beds[i];
    }
    var newBed = {
      id: bedId,
      detail: 'Live edge telemetry active.',
      status: 'Calm',
      level: 'calm',
      score: 0.0,
      peak: 0.0,
      trend: 'stable',
      site: 'NONE',
      activeZone: 'NONE',
      title: 'Calm / Baseline Comfort',
      conf: 90,
      guide: 'Continue routine 3D non-verbal surveillance.',
      facs: [
        ['Brow furrow', 'AU4', 0],
        ['Eye squeeze', 'AU6/7', 0],
        ['Lip grimace', 'AU9/10', 0],
        ['Body agitation', 'CPOT', 0],
      ],
      rass: { score: 0, label: 'Alert & calm', rows: [] },
      isLive: true,
      activeAlertId: null,
      patientCtx: null,
      bodyStats: null,
      scoreHistory: [0.0],
      lastRassLogTs: 0,
    };
    beds.push(newBed);
    renderBedTabs();
    return newBed;
  }

  function selectBed(i) {
    bed = beds[i];
    renderBedTabs();
    manualPick = false;
    clearSel();
    applyBed(bed);
    loadPatientContext(bed);
    loadInitialHistory(bed);
  }

  function applyBed(b) {
    renderBedTabs();
    var al = $('alert');
    if (b.alert) {
      al.className = 'alert' + (b.level === 'mild' ? ' warn' : '');
      $('alTitle').textContent = b.alert[0];
      $('alSub').textContent = b.alert[1];
      $('alSus').textContent = b.alertSus || 'SUSTAINED > 4s';
      $('alBtn').textContent = b.alertAcked ? 'Acknowledged' : 'Action Required';
      $('alBtn').className = b.alertAcked ? 'done' : '';
    } else {
      al.className = 'alert hide';
    }

    $('pdTitle').innerHTML = b.title.toUpperCase() + ' <span>(' + b.conf + '%)</span>';
    $('pdGuide').textContent = b.guide;
    $('pdDetail').textContent = b.detail || '';
    $('pdFoot').textContent = b.isLive
      ? 'Live 3D blendshape & world-meter telemetry (' + (b.recSource || 'deterministic') + ')'
      : 'Simulated bed profile · awaiting live camera for ' + b.id;

    if (b.patientCtx) {
      var p = b.patientCtx;
      $('pdPatient').textContent =
        'Rajiv Ghimire 18 yrs · ' +
        p.surgical_history +
        ' · Order: ' +
        p.active_analgesic_order;
    } else {
      $('pdPatient').textContent = 'Rajiv Ghimire 18 yrs';
    }

    $('facs').innerHTML = b.facs
      .map(function (f) {
        return (
          '<div class="fx"><div class="fx-h"><span>' +
          f[0] +
          '<small>' +
          f[1] +
          '</small></span><b>' +
          f[2] +
          '%</b></div><div class="bar"><div style="width:' +
          f[2] +
          '%"></div></div></div>'
        );
      })
      .join('');

    showScore(b.score);
    var col =
      b.level === 'critical'
        ? 'var(--red)'
        : b.level === 'mild'
        ? '#c98a1b'
        : 'var(--green)';
    $('scStat').style.color = col;
    $('scStat').textContent =
      b.level === 'critical'
        ? 'Critical · ' + b.trend
        : b.level === 'mild'
        ? 'Elevated · ' + b.trend
        : 'Low · ' + b.trend;
    $('scPeak').textContent = 'Peak ' + b.peak.toFixed(1);
    var t = $('trend');
    t.textContent =
      b.trend === 'rising' ? '\u2197' : b.trend === 'falling' ? '\u2198' : '\u2192';
    t.style.color = b.trend === 'rising' ? 'var(--red)' : '#334155';

    var r = b.rass,
      sg = function (n) {
        return (n > 0 ? '+' : '') + n;
      };
    $('rassBadge').textContent = sg(r.score) + ' (' + r.label + ')';
    $('rassBadge').className = r.score > 0 ? '' : 'ok';
    $('rassRows').innerHTML = (r.rows || [])
      .map(function (x) {
        return (
          '<tr><td>' +
          x[0] +
          '</td><td>' +
          sg(x[1]) +
          '</td><td>' +
          (x[2] || (x[1] > 0 ? 'Restless' : x[1] < 0 ? 'Moderate sedation' : 'Alert & calm')) +
          '</td></tr>'
        );
      })
      .join('');
    $('rassNote').textContent = b.isLive
      ? 'Live RASS estimation · SQLite audited'
      : 'Estimated RASS · simulated baseline';

    highlightPainZone(b);
  }

  function showScore(v) {
    $('score').textContent = Number(v || 0).toFixed(1);
  }

  function parseRassString(rassStr) {
    var s = String(rassStr || '0 Alert & Calm');
    var m = s.match(/^([+-]?\d+)\s*(.*)$/);
    if (!m) return { score: 0, label: s };
    return { score: parseInt(m[1], 10) || 0, label: m[2] || s };
  }

  function formatHHMM(isoStr) {
    try {
      var d = isoStr ? new Date(isoStr) : new Date();
      return d.toTimeString().slice(0, 5);
    } catch (_e) {
      return '--:--';
    }
  }

  function handleLivePacket(pkt) {
    var b = findOrCreateBed(pkt.bed_id || 'ICU-BED-04');
    b.isLive = true;
    var score = Number(pkt.pain_score || 0);
    b.score = score;
    if (score > b.peak) b.peak = score;

    b.scoreHistory.push(score);
    if (b.scoreHistory.length > 30) b.scoreHistory.shift();
    if (b.scoreHistory.length >= 6) {
      var firstAvg = (b.scoreHistory[0] + b.scoreHistory[1] + b.scoreHistory[2]) / 3;
      var lastAvg =
        (b.scoreHistory[b.scoreHistory.length - 1] +
          b.scoreHistory[b.scoreHistory.length - 2] +
          b.scoreHistory[b.scoreHistory.length - 3]) /
        3;
      if (lastAvg - firstAvg > 0.45) b.trend = 'rising';
      else if (firstAvg - lastAvg > 0.45) b.trend = 'falling';
      else b.trend = 'steady';
    }

    if (pkt.alert_active || score >= 6.0) {
      b.level = 'critical';
      b.status = 'Critical';
    } else if (score >= 4.0) {
      b.level = 'mild';
      b.status = 'Mild';
    } else {
      b.level = 'calm';
      b.status = 'Calm';
    }

    var dt = pkt.distress_type || {};
    var loc = pkt.suspected_location || {};
    var bs = pkt.body_statistics || {};
    var zone = loc.zone || 'NONE';
    var zoneConf = Number(loc.confidence || 0);
    var zoneCue = loc.cue || zone;

    // Also show red guarding marker whenever live 3D guarding or proximity is active
    if (zone === 'NONE' || zone === 'GENERALIZED_NON_LOCALIZED') {
      var bestZ = 'NONE', bestS = 0.0;
      if (bs.zone_scores) {
        Object.keys(bs.zone_scores).forEach(function (k) {
          var s = Number(bs.zone_scores[k] || 0);
          if (s > bestS) {
            bestS = s;
            bestZ = k;
          }
        });
      }
      if (bestZ === 'NONE' && bs.zone_distances_m) {
        Object.keys(bs.zone_distances_m).forEach(function (k) {
          var d = bs.zone_distances_m[k];
          if (d !== null && d !== undefined && Number(d) < 0.30) {
            var s = 1.0 - Number(d) / 0.30;
            if (s > bestS) {
              bestS = s;
              bestZ = k;
            }
          }
        });
      }
      if (bestZ !== 'NONE' && bestS >= 0.22) {
        zone = bestZ;
        zoneConf = bestS;
        zoneCue = bs.guarding_note || '3D protective guarding detected';
      }
    }

    b.activeZone = zone;
    b.site = zoneCue;
    b.conf = Math.round(
      Number(zoneConf > 0 ? zoneConf : dt.confidence || 0) * 100
    );
    b.title =
      (dt.label || 'Calm / Baseline Comfort') +
      (zone !== 'NONE' ? ' — ' + zone.replace(/_/g, ' ') : '');
    b.guide = pkt.nurse_recommendation || b.guide;
    b.recSource = pkt.recommendation_source || 'deterministic';

    b.bodyStats = bs;
    b.detail =
      (loc.cue || 'Monitoring baseline expression') +
      (bs.guarding_note ? ' · ' + bs.guarding_note : '') +
      (bs.avoided_side && bs.avoided_side !== 'NONE'
        ? ' · Limb avoidance: ' + bs.avoided_side
        : '');

    var aus = pkt.action_units || {};
    b.facs = [
      ['Brow furrow', 'AU4', Math.round(Number(aus.brow_furrow || 0) * 100)],
      ['Eye squeeze', 'AU6/7', Math.round(Number(aus.eye_squeeze || 0) * 100)],
      ['Lip grimace', 'AU9/10', Math.round(Number(aus.lip_raise || 0) * 100)],
      ['Body agitation', 'CPOT', Math.round(Number(aus.body_agitation || 0) * 100)],
    ];

    b.activeAlertId = pkt.active_alert_id ?? null;
    if (pkt.alert_active) {
      b.alert = [
        'Sustained pain spike detected — ' + b.id,
        pkt.nurse_recommendation || 'Check patient comfort and analgesia coverage.',
      ];
      b.alertSus = 'SUSTAINED ' + Number(pkt.alert_duration_sec || 0).toFixed(1) + 's';
    } else {
      b.alert = null;
      b.alertAcked = false;
    }

    var parsedRass = parseRassString(pkt.sedation_rass);
    var nowMs = Date.now();
    if (
      !b.rass.rows.length ||
      b.rass.score !== parsedRass.score ||
      nowMs - b.lastRassLogTs > 15000
    ) {
      b.lastRassLogTs = nowMs;
      b.rass.rows.unshift([formatHHMM(pkt.timestamp), parsedRass.score, parsedRass.label]);
      if (b.rass.rows.length > 4) b.rass.rows.pop();
    }
    b.rass.score = parsedRass.score;
    b.rass.label = parsedRass.label;

    if (b === bed) {
      applyBed(b);
      if (!$('modalBackdrop').classList.contains('hide') && !$('paneBody').classList.contains('hide')) {
        renderBodyStatsModal(b);
      }
    } else {
      renderBedTabs();
    }
  }

  /* ---------- REST API Integrations ---------- */
  async function loadPatientContext(b) {
    try {
      var res = await fetch(API_BASE + '/api/patient/' + encodeURIComponent(b.id));
      if (res.ok) {
        b.patientCtx = await res.json();
        if (b === bed) applyBed(b);
      }
    } catch (_e) {}
  }

  async function loadInitialHistory(b) {
    try {
      var res = await fetch(API_BASE + '/api/history/' + encodeURIComponent(b.id) + '?limit=20');
      if (!res.ok) return;
      var data = await res.json();
      var rows = data.telemetry || [];
      if (rows.length > 0 && !b.isLive) {
        var latest = rows[rows.length - 1];
        b.score = Number(latest.pain_score || b.score);
        b.peak = Math.max.apply(
          null,
          rows.map(function (r) { return Number(r.pain_score || 0); })
        );
        var pr = parseRassString(latest.rass_level);
        b.rass.score = pr.score;
        b.rass.label = pr.label;
        b.rass.rows = rows
          .slice(-3)
          .reverse()
          .map(function (r) {
            var p = parseRassString(r.rass_level);
            return [formatHHMM(r.timestamp), p.score, p.label];
          });
        if (b === bed) applyBed(b);
      }
    } catch (_e) {}
  }

  /* ---------- Alert Acknowledgment & Calibration ---------- */
  $('alBtn').onclick = async function () {
    var btn = this;
    btn.textContent = 'Acknowledged';
    btn.className = 'done';
    bed.alertAcked = true;
    if (bed.activeAlertId != null) {
      try {
        await fetch(API_BASE + '/api/alerts/' + bed.activeAlertId + '/acknowledge', {
          method: 'POST',
        });
      } catch (_e) {}
    }
  };

  $('bCalib').onclick = async function () {
    var btn = this;
    btn.textContent = 'Calibrating 5s…';
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ command: 'CALIBRATE' }));
    }
    try {
      var res = await fetch(API_BASE + '/api/calibrate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ bed_id: bed.id }),
      });
      var d = await res.json();
      btn.textContent = d.edge_clients_notified > 0 ? 'Calibrating (Sent)' : 'No Camera Connected';
    } catch (_e) {
      btn.textContent = 'Calibrate Failed';
    }
    setTimeout(function () {
      btn.textContent = 'Calibrate (5s)';
    }, 5200);
  };

  $('bNext').onclick = function () {
    selectBed((beds.indexOf(bed) + 1) % beds.length);
  };

  /* ---------- Clinical Modal Drawer (EMR, 3D Body Stats, Medication) ---------- */
  function openModal(tabName) {
    $('modalBackdrop').classList.remove('hide');
    $('modalSub').textContent = bed.id + ' · Rajiv Ghimire 18 yrs';
    switchModalTab(tabName);
  }
  function switchModalTab(tabName) {
    ['Emr', 'Body', 'Med'].forEach(function (t) {
      $('tab' + t).classList.toggle('on', t.toLowerCase() === tabName);
      $('pane' + t).classList.toggle('hide', t.toLowerCase() !== tabName);
    });
    if (tabName === 'emr') fetchEmrReport();
    if (tabName === 'body') fetchBodyStats();
    if (tabName === 'med') fetchMedHistory();
  }
  $('modalClose').onclick = function () {
    $('modalBackdrop').classList.add('hide');
  };
  $('modalBackdrop').onclick = function (e) {
    if (e.target === $('modalBackdrop')) $('modalBackdrop').classList.add('hide');
  };
  $('tabEmr').onclick = function () { switchModalTab('emr'); };
  $('tabBody').onclick = function () { switchModalTab('body'); };
  $('tabMed').onclick = function () { switchModalTab('med'); };
  $('bEmr').onclick = function () { openModal('emr'); };
  $('bStats').onclick = function () { openModal('body'); };

  async function fetchEmrReport() {
    $('emrText').textContent = 'Generating EMR shift handoff report…';
    try {
      var res = await fetch(API_BASE + '/api/shift-report/' + encodeURIComponent(bed.id));
      var data = await res.json();
      $('emrSource').textContent = 'Synthesis Source: ' + (data.source || 'offline');
      $('emrText').textContent = data.report || 'No shift report available.';
    } catch (e) {
      $('emrText').textContent = 'Failed to fetch shift report: ' + e;
    }
  }

  function renderBodyStatsModal(b, apiData) {
    var bs = (apiData && apiData.live) || b.bodyStats || {};
    var hist = (apiData && apiData.historical_summary) || {};
    var cards = [
      ['Pose Detected', bs.pose_detected ? 'YES (' + (bs.visible_pose_landmarks || 0) + '/33)' : 'NO'],
      ['3D Guarded Zone', bs.guarded_zone || b.activeZone || 'NONE'],
      ['Left / Right Wrist (m/s)', (bs.left_wrist_velocity || 0).toFixed(2) + ' / ' + (bs.right_wrist_velocity || 0).toFixed(2)],
      ['Left / Right Leg (m/s)', (bs.left_leg_velocity || 0).toFixed(2) + ' / ' + (bs.right_leg_velocity || 0).toFixed(2)],
      ['Limb Asymmetry', Math.round((bs.limb_asymmetry || 0) * 100) + '% (' + (bs.avoided_side || 'NONE') + ')'],
      ['Torso Tilt', (bs.torso_tilt_deg || 0).toFixed(1) + '°'],
      ['DB Samples', String(hist.sample_count || 0)],
      ['Mean / Peak Agitation', (hist.mean_body_agitation || 0) + ' / ' + (hist.peak_body_agitation || 0)],
    ];
    $('bodyStatsSummary').innerHTML = cards
      .map(function (c) {
        return '<div class="bs-box"><span class="lbl">' + c[0] + '</span><b>' + c[1] + '</b></div>';
      })
      .join('');
    $('bodyStatsRaw').textContent = JSON.stringify(
      apiData || { live: bs, note: 'Live WebSocket stream' },
      null,
      2
    );
  }

  async function fetchBodyStats() {
    try {
      var res = await fetch(API_BASE + '/api/body-stats/' + encodeURIComponent(bed.id));
      var data = await res.json();
      renderBodyStatsModal(bed, data);
    } catch (e) {
      $('bodyStatsRaw').textContent = 'Error loading 3D body stats: ' + e;
    }
  }

  async function fetchMedHistory() {
    try {
      var res = await fetch(API_BASE + '/api/history/' + encodeURIComponent(bed.id));
      var data = await res.json();
      var meds = data.medications || [];
      $('medHistory').textContent = meds.length
        ? JSON.stringify(meds, null, 2)
        : 'No analgesic administrations logged for ' + bed.id + ' yet.';
    } catch (e) {
      $('medHistory').textContent = 'Error loading medication log: ' + e;
    }
  }

  $('medSubmit').onclick = async function () {
    var drug = $('medDrug').value.trim();
    var dose = $('medDose').value.trim();
    if (!drug || !dose) {
      $('medStatus').textContent = 'Enter both drug name and dosage.';
      return;
    }
    try {
      var res = await fetch(API_BASE + '/api/medication', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ bed_id: bed.id, drug_name: drug, dosage: dose }),
      });
      var data = await res.json();
      var m = data.medication || {};
      $('medStatus').textContent =
        'Logged ' + m.drug_name + ' (' + m.dosage + ') at pain ' + m.pre_med_pain + '/10.';
      $('medDrug').value = '';
      $('medDose').value = '';
      fetchMedHistory();
    } catch (e) {
      $('medStatus').textContent = 'Failed to log medication: ' + e;
    }
  };

  /* ---------- WebSocket + Health Polling ---------- */
  var ws = null;
  var wsOpen = false;
  var edgeLiveCount = 0;

  function updateLiveBadge() {
    var badge = $('liveBadge'),
      txt = $('liveText');
    if (!wsOpen) {
      badge.className = 'live off';
      txt.textContent = 'Reconnecting…';
    } else if (edgeLiveCount > 0) {
      badge.className = 'live';
      txt.textContent = 'Live monitoring (' + edgeLiveCount + ' cam)';
    } else {
      badge.className = 'live warn';
      txt.textContent = 'Server ready · camera standby';
    }
  }

  function connectWS() {
    ws = new WebSocket(WS_URL);
    ws.onopen = function () {
      wsOpen = true;
      updateLiveBadge();
    };
    ws.onmessage = function (ev) {
      try {
        handleLivePacket(JSON.parse(ev.data));
      } catch (_err) {}
    };
    ws.onclose = function () {
      wsOpen = false;
      updateLiveBadge();
      setTimeout(connectWS, 2000);
    };
    ws.onerror = function () {
      ws.close();
    };
  }

  async function pollHealth() {
    try {
      var res = await fetch(API_BASE + '/api/health');
      if (!res.ok) throw new Error('HTTP ' + res.status);
      var data = await res.json();
      edgeLiveCount = Number(data.edge_streams_connected || 0);
      updateLiveBadge();
    } catch (_e) {
      wsOpen = false;
      updateLiveBadge();
    }
  }

  /* ---------- Boot ---------- */
  var initialIdx = beds.indexOf(bed);
  selectBed(initialIdx >= 0 ? initialIdx : 0);
  connectWS();
  pollHealth();
  setInterval(pollHealth, 3000);

  /* ---------- Render Loop (60 FPS Smooth Multi-Zone Heatmap) ---------- */
  var t0 = performance.now();
  var crimsonCol = new THREE.Color(0xe11d48);
  var softPinkCol = new THREE.Color(0xfb7185);
  var boneBaseCol = new THREE.Color(0xefece6);
  var meshHeatMap = new Map();

  (function loop() {
    requestAnimationFrame(loop);
    var t = (performance.now() - t0) / 1000;
    var pulseFreq = 3.2 + currentAgitation * 6.5;
    var pulseWave = 0.5 + 0.5 * Math.sin(t * pulseFreq);

    currentLateralBias += (targetLateralBias - currentLateralBias) * 0.14;

    if (model && skinBox) {
      meshHeatMap.clear();
      ZONE_NAMES.forEach(function (z) {
        var zv = zoneVisuals[z];
        zv.current += (zv.target - zv.current) * 0.14;
        if (zv.current < 0.01 && zv.target === 0) zv.current = 0;

        var spec = zoneTargetSpecs(z);
        if (zv.posReady) {
          zv.sprite.position.copy(zv.basePos);
          if (z === 'CHEST_THORACIC' || z === 'ABDOMEN') {
            zv.sprite.position.addScaledVector(lrAxisLocal, currentLateralBias * 0.16);
          }
          if (zv.current > 0.02) {
            zv.sprite.visible = true;
            var baseScale = (spec ? spec.size : 0.7) * (0.65 + 0.55 * zv.current + 0.10 * pulseWave);
            zv.sprite.scale.set(baseScale, baseScale, 1);
            zv.spriteMat.opacity = Math.min(0.92, zv.current * (0.72 + 0.22 * pulseWave));
          } else {
            zv.sprite.visible = false;
            zv.spriteMat.opacity = 0;
          }
        }

        // Accumulate smooth per-mesh redness intensity (respecting left/right bias on ribs)
        if (zv.current > 0.01) {
          zv.meshes.forEach(function (topObj) {
            var w = zv.current;
            var nm = topObj.name || '';
            if ((z === 'CHEST_THORACIC' || z === 'ABDOMEN') && Math.abs(currentLateralBias) > 0.15) {
              if (/_l$/.test(nm)) w *= currentLateralBias > 0 ? 1.0 : Math.max(0.25, 1.0 + currentLateralBias * 0.75);
              if (/_r$/.test(nm)) w *= currentLateralBias < 0 ? 1.0 : Math.max(0.25, 1.0 - currentLateralBias * 0.75);
            }
            var prev = meshHeatMap.get(topObj) || 0;
            if (w > prev) meshHeatMap.set(topObj, w);
          });
        }
      });

      // Apply smooth color + emissive redness across all skeleton meshes
      tops.forEach(function (topObj) {
        if (topObj.userData.layer !== 'skeleton' || topObj === cur) return;
        var intensity = meshHeatMap.get(topObj) || 0;
        topObj.traverse(function (m) {
          if (!m.isMesh || !m.material || !m.material.color) return;
          if (m.userData.oc === undefined) m.userData.oc = m.material.color.getHex();
          if (intensity > 0.01) {
            var baseC = boneBaseCol.setHex(m.userData.oc);
            var targetC = intensity > 0.55 ? crimsonCol : softPinkCol;
            m.material.color.copy(baseC).lerp(targetC, Math.min(1, intensity * 0.95));
            if (m.material.emissive) {
              m.material.emissive.setRGB(
                intensity * (0.48 + 0.18 * pulseWave),
                intensity * 0.04,
                intensity * 0.07
              );
            }
          } else {
            m.material.color.setHex(m.userData.oc);
            if (m.material.emissive) m.material.emissive.setHex(0x000000);
          }
        });
      });

      if (hasPrimaryPainPos && bed && zoneVisuals[bed.activeZone] && zoneVisuals[bed.activeZone].current > 0.05) {
        painGroup.visible = true;
        var liveTargetPos = zoneVisuals[bed.activeZone].sprite.position;
        painGroup.position.lerp(liveTargetPos, 0.22);
        var ringScale = 0.85 + 0.35 * zoneVisuals[bed.activeZone].current + 0.18 * pulseWave;
        painRing.scale.setScalar(ringScale);
        painRingMat.opacity = 0.55 + 0.38 * pulseWave;
        painCoreMat.opacity = 0.60 + 0.35 * zoneVisuals[bed.activeZone].current;
        painRing.lookAt(cam.position);
      } else {
        painGroup.visible = false;
      }
    }
    if (target !== null) {
      rotY += (target - rotY) * 0.12;
      if (Math.abs(target - rotY) < 0.002) {
        rotY = target;
        target = null;
      }
    } else if (spin && !drag) rotY += 0.01;
    else if (!drag) {
      rotY += vel;
      vel *= 0.93;
    }
    body.rotation.y = rotY;
    cam.position.z += (zoom - cam.position.z) * 0.15;
    var a = ((rotY % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI),
      fr = Math.cos(a) > 0;
    bF.classList.toggle('on', fr);
    bB.classList.toggle('on', !fr);
    renderer.render(scene, cam);
  })();
})();

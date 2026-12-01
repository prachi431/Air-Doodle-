/**
 * ✨ Air Doodle – game.js  (v5 – 1-Hand or 2-Hands Index-Finger Gesture + 60fps)
 *
 * Hands-free Gesture Control:
 *  • Choose 1-Hand (one index finger) or 2-Hands (both index fingers at once).
 *  • Point ONLY your index finger (middle, ring, pinky curled) for 3 consecutive
 *    frames (~100ms) to start drawing smoothly in the air.
 *  • Curl your index finger (fist) or open your hand for 4 consecutive frames
 *    to finish the stroke, cache it into an offscreen sticker sprite, play
 *    the whoosh + pop sound, and zoom it forward to float beside you.
 *
 * Performance:
 *  • Decoupled 60fps renderLoop and throttled detectionLoop (640×480 input).
 *  • Incremental per-hand inkCanvas drawing with two-stroke glow (no ctx.shadowBlur).
 *  • Pre-rendered offscreen sticker sprites and capped circle particles.
 */

// ============================================================
// 0.  IMPORTS
// ============================================================
import {
  HandLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

// ============================================================
// 1.  CONSTANTS
// ============================================================
const PALETTE = [
  { name: "Pink",     hex: "#FF8FB1" },
  { name: "Mint",     hex: "#6ED5B8" },
  { name: "Lavender", hex: "#C9A0DC" },
  { name: "Yellow",   hex: "#FFD97D" },
  { name: "Sky",      hex: "#74C0E0" },
  { name: "Peach",    hex: "#FFAD8A" },
  { name: "White",    hex: "#FFFFFF" },
];

const DETECT_W          = 640;    // downscaled width for MediaPipe input
const DETECT_H          = 480;    // downscaled height
const MIN_MOVE_PX       = 3;      // ignore micro-movements below 3px
const LERP_FACTOR       = 0.55;   // exponential smoothing on fingertip
const BRUSH_WIDTH       = 7;      // core stroke width px
const GLOW_ALPHA        = 0.22;   // soft glow under-stroke opacity
const GLOW_MULT         = 3.5;    // glow width multiplier vs core
const MAX_PARTICLES     = 40;     // cap on active sparkle particles
const SPAWN_COOLDOWN_MS = 600;
const TRAIL_MAX_PTS     = 1200;

// Strict gesture thresholds & debounce frame counts
const EXTEND_MARGIN      = 0.035; // Landmark 8 must be clearly above Landmark 6
const CURL_MARGIN        = 0.0;   // Middle/ring/pinky tips must be below PIPs
const POINT_START_FRAMES = 3;     // consecutive pointing frames to start (~100ms)
const STOP_DRAW_FRAMES   = 4;     // consecutive non-pointing frames to finish & spawn

// ============================================================
// 2.  DOM REFS
// ============================================================
const startOverlay    = document.getElementById("startOverlay");
const startOneHandBtn = document.getElementById("startOneHandBtn");
const startTwoHandBtn = document.getElementById("startTwoHandBtn");
const startBtn        = document.getElementById("startBtn");
const cameraError     = document.getElementById("cameraError");
const gameArea        = document.getElementById("gameArea");
const video           = document.getElementById("webcam");
const trailCanvas     = document.getElementById("trailCanvas");
const stickerCanvas   = document.getElementById("stickerCanvas");
const fingerCursor    = document.getElementById("fingerCursor");
const fingerCursor2   = document.getElementById("fingerCursor2");
const toolbar         = document.getElementById("toolbar");
const colorSwatches   = document.getElementById("colorSwatches");
const rainbowBtn      = document.getElementById("rainbowBtn");
const glitterBtn      = document.getElementById("glitterBtn");
const handsModeBtn    = document.getElementById("handsModeBtn");
const undoBtn         = document.getElementById("undoBtn");
const deleteBtn       = document.getElementById("deleteBtn");
const clearBtn        = document.getElementById("clearBtn");
const snapBtn         = document.getElementById("snapBtn");
const muteBtn         = document.getElementById("muteBtn");
const helpBtn         = document.getElementById("helpBtn");
const helpPopover     = document.getElementById("helpPopover");
const helpClose       = document.getElementById("helpClose");
const statusBadge     = document.getElementById("statusBadge");
const snapFlash       = document.getElementById("snapFlash");
const poofContainer   = document.getElementById("poofContainer");

const trailCtx   = trailCanvas.getContext("2d");
const stickerCtx = stickerCanvas.getContext("2d");

// ============================================================
// 3.  OFFSCREEN CANVASES & PER-HAND STATE
// ============================================================

// Downscaled canvas fed to MediaPipe
const detectCanvas = document.createElement("canvas");
detectCanvas.width  = DETECT_W;
detectCanvas.height = DETECT_H;
const detectCtx = detectCanvas.getContext("2d", { willReadFrequently: false });

function createHandState(cursorEl, rainbowOffset = 0) {
  const inkCanvas = document.createElement("canvas");
  const inkCtx    = inkCanvas.getContext("2d");
  return {
    cursorEl,
    inkCanvas,
    inkCtx,
    sx: 0,
    sy: 0,
    visible: false,
    drawing: false,
    smoothX: 0,
    smoothY: 0,
    firstDetection: true,
    pointFrames: 0,
    nonPointFrames: 0,
    activelyDrawing: false,
    currentStroke: [],
    lastTrailPt: null,
    lastSpawnTime: 0,
    spawnLocked: false,
    rainbowAngle: rainbowOffset,
  };
}

const handStates = [
  createHandState(fingerCursor, 0),
  createHandState(fingerCursor2, 180),
];

function resizeCanvases() {
  const W = window.innerWidth, H = window.innerHeight;
  trailCanvas.width   = W; trailCanvas.height   = H;
  stickerCanvas.width = W; stickerCanvas.height = H;
  for (const slot of handStates) {
    slot.inkCanvas.width  = W;
    slot.inkCanvas.height = H;
  }
}
window.addEventListener("resize", resizeCanvases);
resizeCanvases();

// ============================================================
// 4.  SHARED STATE
// ============================================================
let twoHandsMode = false; // false = 1 index finger, true = both index fingers

// Brush & mode state
let currentColor = PALETTE[0].hex;
let rainbowMode  = false;
let glitterMode  = false;
let deleteMode   = false;

// Stickers
let stickers         = [];
let stickerIdCounter = 0;

// Audio
let audioCtx = null;
let muted    = false;

// Misc
let handLandmarker = null;
let lastDetectTime = -1;
let toolbarHovered = false;

// ============================================================
// 5.  AUDIO  (Web Audio API — zero external files)
// ============================================================
function getAudioCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") audioCtx.resume();
  return audioCtx;
}

let _sparkTick = 0;
function tickDrawingSound(x01) {
  if (++_sparkTick % 6 !== 0 || muted) return;
  const ctx  = getAudioCtx();
  const freq = 800 + x01 * 1200;
  const osc  = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type   = "sine";
  osc.frequency.setValueAtTime(freq, ctx.currentTime);
  osc.frequency.exponentialRampToValueAtTime(freq * 1.4, ctx.currentTime + 0.08);
  gain.gain.setValueAtTime(0.07, ctx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.18);
  osc.connect(gain); gain.connect(ctx.destination);
  osc.start(); osc.stop(ctx.currentTime + 0.18);
}

function playSpawnWhoosh() {
  if (muted) return;
  const ctx  = getAudioCtx(), t = ctx.currentTime;
  const len  = Math.floor(ctx.sampleRate * 0.4);
  const buf  = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
  const noise = ctx.createBufferSource(); noise.buffer = buf;
  const bpf   = ctx.createBiquadFilter(); bpf.type = "bandpass";
  bpf.frequency.setValueAtTime(600, t);
  bpf.frequency.exponentialRampToValueAtTime(2800, t + 0.3);
  bpf.Q.value = 1.5;
  const gW = ctx.createGain();
  gW.gain.setValueAtTime(0.25, t);
  gW.gain.exponentialRampToValueAtTime(0.0001, t + 0.4);
  noise.connect(bpf); bpf.connect(gW); gW.connect(ctx.destination);
  noise.start(t); noise.stop(t + 0.4);

  const osc = ctx.createOscillator(); osc.type = "sine";
  osc.frequency.setValueAtTime(440, t + 0.25);
  osc.frequency.exponentialRampToValueAtTime(880, t + 0.33);
  osc.frequency.exponentialRampToValueAtTime(660, t + 0.45);
  const gP = ctx.createGain();
  gP.gain.setValueAtTime(0.18, t + 0.25);
  gP.gain.exponentialRampToValueAtTime(0.0001, t + 0.5);
  osc.connect(gP); gP.connect(ctx.destination);
  osc.start(t + 0.25); osc.stop(t + 0.51);
}

function playButtonPop() {
  if (muted) return;
  const ctx = getAudioCtx(), t = ctx.currentTime;
  const osc = ctx.createOscillator(); osc.type = "sine";
  osc.frequency.setValueAtTime(600, t);
  osc.frequency.exponentialRampToValueAtTime(900, t + 0.06);
  const gain = ctx.createGain();
  gain.gain.setValueAtTime(0.15, t);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.12);
  osc.connect(gain); gain.connect(ctx.destination);
  osc.start(t); osc.stop(t + 0.13);
}

function playDeletePop() {
  if (muted) return;
  const ctx = getAudioCtx(), t = ctx.currentTime;
  const osc = ctx.createOscillator(); osc.type = "sine";
  osc.frequency.setValueAtTime(680, t);
  osc.frequency.exponentialRampToValueAtTime(240, t + 0.18);
  const gain = ctx.createGain();
  gain.gain.setValueAtTime(0.16, t);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.2);
  osc.connect(gain); gain.connect(ctx.destination);
  osc.start(t); osc.stop(t + 0.21);
}

function playPoofSound() {
  if (muted) return;
  const ctx  = getAudioCtx(), t = ctx.currentTime;
  const len  = Math.floor(ctx.sampleRate * 0.6);
  const buf  = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
  const noise = ctx.createBufferSource(); noise.buffer = buf;
  const lpf   = ctx.createBiquadFilter(); lpf.type = "lowpass";
  lpf.frequency.setValueAtTime(400, t);
  lpf.frequency.exponentialRampToValueAtTime(80, t + 0.5);
  const gain = ctx.createGain();
  gain.gain.setValueAtTime(0.3, t);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.6);
  noise.connect(lpf); lpf.connect(gain); gain.connect(ctx.destination);
  noise.start(t); noise.stop(t + 0.65);
  [0, 0.08, 0.16].forEach((d, i) => {
    const o = ctx.createOscillator(); o.type = "sine";
    o.frequency.value = 523 + i * 263;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.1, t + d);
    g.gain.exponentialRampToValueAtTime(0.0001, t + d + 0.25);
    o.connect(g); g.connect(ctx.destination);
    o.start(t + d); o.stop(t + d + 0.26);
  });
}

// ============================================================
// 6.  HAND MODE SWITCHER  (1 Hand vs 2 Hands)
// ============================================================
function resetHandSlot(slot) {
  slot.visible         = false;
  slot.drawing         = false;
  slot.firstDetection  = true;
  slot.pointFrames     = 0;
  slot.nonPointFrames  = 0;
  slot.activelyDrawing = false;
  slot.currentStroke   = [];
  slot.lastTrailPt     = null;
  slot.inkCtx.clearRect(0, 0, slot.inkCanvas.width, slot.inkCanvas.height);
}

async function setTwoHandsMode(enabled, announce = true) {
  twoHandsMode = enabled;

  // Sync start overlay pills & toolbar button
  startOneHandBtn.classList.toggle("active", !twoHandsMode);
  startTwoHandBtn.classList.toggle("active", twoHandsMode);
  handsModeBtn.classList.toggle("active", twoHandsMode);
  handsModeBtn.textContent = twoHandsMode ? "2🙌" : "1☝️";
  handsModeBtn.title = twoHandsMode
    ? "2-Hands Mode active (click for 1-Hand Mode)"
    : "1-Hand Mode active (click for 2-Hands Mode)";

  // If switching back to 1-hand mode, finish/clean up second hand slot
  if (!twoHandsMode) {
    const slot2 = handStates[1];
    if (slot2.currentStroke.length >= 4) {
      finishAndSpawnStroke(slot2);
    }
    resetHandSlot(slot2);
  }

  // Update MediaPipe numHands dynamically if already loaded
  if (handLandmarker) {
    try {
      await handLandmarker.setOptions({ numHands: twoHandsMode ? 2 : 1 });
    } catch (err) {
      console.warn("Could not update numHands dynamically:", err);
    }
  }

  if (announce) {
    showStatus(
      twoHandsMode
        ? "🙌 2-Hands Mode! Draw with both index fingers~"
        : "☝️ 1-Hand Mode! Point one index finger to draw~",
      2500
    );
  }
}

startOneHandBtn.addEventListener("click", () => {
  setTwoHandsMode(false, false);
  playButtonPop();
});

startTwoHandBtn.addEventListener("click", () => {
  setTwoHandsMode(true, false);
  playButtonPop();
});

handsModeBtn.addEventListener("click", () => {
  setTwoHandsMode(!twoHandsMode, true);
  playButtonPop();
});

// ============================================================
// 7.  TOOLBAR SETUP
// ============================================================
function setDeleteMode(enabled) {
  deleteMode = enabled;
  deleteBtn.classList.toggle("active", deleteMode);
  gameArea.classList.toggle("delete-mode", deleteMode);
  if (deleteMode) {
    showStatus("🧹 Click any floating drawing to delete it!", 2800);
  }
}

(function buildColorSwatches() {
  PALETTE.forEach((p, i) => {
    const btn = document.createElement("button");
    btn.className = "swatch" + (i === 0 ? " active" : "");
    btn.style.background = p.hex;
    btn.title = p.name;
    btn.addEventListener("click", () => {
      currentColor = p.hex; rainbowMode = false; glitterMode = false;
      rainbowBtn.classList.remove("active"); glitterBtn.classList.remove("active");
      setDeleteMode(false);
      document.querySelectorAll(".swatch").forEach(s => s.classList.remove("active"));
      btn.classList.add("active");
      playButtonPop();
    });
    colorSwatches.appendChild(btn);
  });
})();

rainbowBtn.addEventListener("click", () => {
  rainbowMode = !rainbowMode; glitterMode = false;
  rainbowBtn.classList.toggle("active", rainbowMode);
  glitterBtn.classList.remove("active");
  setDeleteMode(false);
  playButtonPop();
});

glitterBtn.addEventListener("click", () => {
  glitterMode = !glitterMode; rainbowMode = false;
  glitterBtn.classList.toggle("active", glitterMode);
  rainbowBtn.classList.remove("active");
  setDeleteMode(false);
  playButtonPop();
});

undoBtn.addEventListener("click", () => {
  deleteLastDrawing();
});

deleteBtn.addEventListener("click", () => {
  setDeleteMode(!deleteMode);
  playButtonPop();
});

clearBtn.addEventListener("click", () => {
  setDeleteMode(false);
  clearAll();
  playPoofSound();
});

snapBtn.addEventListener("click", () => {
  takeSnapshot();
  playButtonPop();
});

muteBtn.addEventListener("click", () => {
  muted = !muted;
  muteBtn.textContent = muted ? "🔇" : "🔊";
  playButtonPop();
});

// Click a floating sticker in Delete Mode to remove it
stickerCanvas.addEventListener("click", e => {
  if (!deleteMode) return;
  const x = e.clientX, y = e.clientY;
  for (let i = stickers.length - 1; i >= 0; i--) {
    const s  = stickers[i];
    const hw = (s.sprite.width  * s.scale) / 2 + 16;
    const hh = (s.sprite.height * s.scale) / 2 + 16;
    if (x >= s.x - hw && x <= s.x + hw && y >= s.y - hh && y <= s.y + hh) {
      s.alive = false;
      spawnPoofAt(s.x, s.y, 8);
      playDeletePop();
      showStatus("🧹 Drawing deleted~", 1500);
      return;
    }
  }
});

// ============================================================
// 8.  HELP POPOVER (top-right)
// ============================================================
helpBtn.addEventListener("click", () => {
  helpPopover.classList.toggle("hidden");
  playButtonPop();
});

helpClose.addEventListener("click", () => {
  helpPopover.classList.add("hidden");
  playButtonPop();
});

document.addEventListener("click", e => {
  if (!helpPopover.classList.contains("hidden") &&
      !helpBtn.contains(e.target) && !helpPopover.contains(e.target)) {
    helpPopover.classList.add("hidden");
  }
});

// ============================================================
// 9.  DELETE LAST / CLEAR / SNAPSHOT
// ============================================================
function deleteLastDrawing() {
  // Check if any hand currently has an active stroke on inkCanvas
  for (let i = handStates.length - 1; i >= 0; i--) {
    const slot = handStates[i];
    if (slot.currentStroke.length > 0) {
      slot.currentStroke   = [];
      slot.lastTrailPt     = null;
      slot.activelyDrawing = false;
      slot.drawing         = false;
      slot.inkCtx.clearRect(0, 0, slot.inkCanvas.width, slot.inkCanvas.height);
      playDeletePop();
      showStatus("↩️ Stroke removed!", 1500);
      return;
    }
  }
  if (stickers.length > 0) {
    const removed = stickers.pop();
    spawnPoofAt(removed.x, removed.y, 10);
    playDeletePop();
    showStatus("↩️ Last drawing deleted!", 1500);
    return;
  }
  playButtonPop();
  showStatus("✨ Nothing to delete yet!", 1500);
}

function clearAll() {
  for (const slot of handStates) {
    resetHandSlot(slot);
  }
  stickers = [];
  trailCtx.clearRect(0, 0, trailCanvas.width, trailCanvas.height);
  stickerCtx.clearRect(0, 0, stickerCanvas.width, stickerCanvas.height);
  spawnPoofParticles();
  showStatus("💥 Cleared! Poof~");
}

function spawnPoofAt(cx, cy, count = 8) {
  const emojis = ["✨","💫","🌸","⭐","🩷","💜"];
  for (let i = 0; i < count; i++) {
    const el = document.createElement("div");
    el.className   = "poof-particle";
    el.textContent = emojis[i % emojis.length];
    el.style.left  = (cx + (Math.random() - 0.5) * 80) + "px";
    el.style.top   = (cy + (Math.random() - 0.5) * 80) + "px";
    el.style.animationDelay = (Math.random() * 0.15) + "s";
    el.style.fontSize = (0.9 + Math.random() * 0.7) + "rem";
    poofContainer.appendChild(el);
    setTimeout(() => el.remove(), 1000);
  }
}

function spawnPoofParticles() {
  const emojis = ["✨","💫","🌸","⭐","🩷","💜","🌟","💛"];
  for (let i = 0; i < 20; i++) {
    const el = document.createElement("div");
    el.className   = "poof-particle";
    el.textContent = emojis[i % emojis.length];
    el.style.left  = Math.random() * 100 + "vw";
    el.style.top   = (30 + Math.random() * 50) + "vh";
    el.style.animationDelay = (Math.random() * 0.4) + "s";
    el.style.fontSize = (1 + Math.random() * 1.2) + "rem";
    poofContainer.appendChild(el);
    setTimeout(() => el.remove(), 1200);
  }
}

function takeSnapshot() {
  const snap = document.createElement("canvas");
  snap.width  = trailCanvas.width;
  snap.height = trailCanvas.height;
  const ctx   = snap.getContext("2d");
  ctx.save(); ctx.translate(snap.width, 0); ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, snap.width, snap.height);
  ctx.restore();
  ctx.drawImage(handStates[0].inkCanvas, 0, 0);
  if (twoHandsMode) ctx.drawImage(handStates[1].inkCanvas, 0, 0);
  ctx.drawImage(stickerCanvas, 0, 0);
  snapFlash.classList.remove("hidden");
  setTimeout(() => snapFlash.classList.add("hidden"), 500);
  const link = document.createElement("a");
  link.download = "air-doodle-" + Date.now() + ".png";
  link.href     = snap.toDataURL("image/png");
  link.click();
  showStatus("📷 Snapshot saved!");
}

// ============================================================
// 10. STATUS BADGE
// ============================================================
let _statusTO = null;
function showStatus(msg, duration = 2500) {
  statusBadge.textContent = msg;
  statusBadge.classList.add("show");
  clearTimeout(_statusTO);
  _statusTO = setTimeout(() => statusBadge.classList.remove("show"), duration);
}

// ============================================================
// 11. MEDIAPIPE INIT  (High confidence to avoid false positives)
// ============================================================
async function initMediaPipe() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode:                "VIDEO",
    numHands:                   twoHandsMode ? 2 : 1,
    minHandDetectionConfidence: 0.75,
    minHandPresenceConfidence:  0.75,
    minTrackingConfidence:      0.75,
  });
}

// ============================================================
// 12. STRICT "POINTING ONLY" GESTURE CLASSIFICATION
// ============================================================
function isPointingPose(L) {
  if (!L || L.length < 21) return false;

  // Index extended: tip (Landmark 8) well above PIP joint (Landmark 6)
  const indexExtended = (L[6].y - L[8].y) > EXTEND_MARGIN;

  // Middle, ring, pinky curled down: tips below PIP joints
  const middleCurled  = L[12].y > L[10].y + CURL_MARGIN;
  const ringCurled    = L[16].y > L[14].y + CURL_MARGIN;
  const pinkyCurled   = L[20].y > L[18].y + CURL_MARGIN;

  return indexExtended && middleCurled && ringCurled && pinkyCurled;
}

// ============================================================
// 13. STROKE DRAWING  (incremental per hand, no shadowBlur)
// ============================================================
function getCurrentColor(slot) {
  if (rainbowMode) {
    slot.rainbowAngle = (slot.rainbowAngle + 3) % 360;
    return `hsl(${slot.rainbowAngle},90%,65%)`;
  }
  if (glitterMode) return `hsl(${(Math.random() * 360) | 0},85%,70%)`;
  return currentColor;
}

function drawSegmentToInk(ctx, x0, y0, x1, y1, color, size) {
  ctx.lineCap  = "round";
  ctx.lineJoin = "round";

  // Wide low-alpha under-stroke for pastel glow
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.strokeStyle = color;
  ctx.lineWidth   = size * GLOW_MULT;
  ctx.globalAlpha = GLOW_ALPHA;
  ctx.stroke();

  // Bright core stroke
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.strokeStyle = color;
  ctx.lineWidth   = size;
  ctx.globalAlpha = 1;
  ctx.stroke();

  // Glitter scatter circles
  if (glitterMode && Math.random() < 0.25) {
    const r = 1.5 + Math.random() * 2.5;
    ctx.beginPath();
    ctx.arc(
      x1 + (Math.random() - 0.5) * 22,
      y1 + (Math.random() - 0.5) * 22,
      r, 0, Math.PI * 2
    );
    ctx.fillStyle   = `hsl(${(Math.random() * 360) | 0},100%,80%)`;
    ctx.globalAlpha = 0.55 + Math.random() * 0.4;
    ctx.fill();
    ctx.globalAlpha = 1;
  }
}

function addTrailPoint(slot, sx, sy) {
  if (slot.lastTrailPt) {
    const dx = sx - slot.lastTrailPt.x, dy = sy - slot.lastTrailPt.y;
    if (dx * dx + dy * dy < MIN_MOVE_PX * MIN_MOVE_PX) return;
  }

  const color = getCurrentColor(slot);
  const size  = glitterMode ? BRUSH_WIDTH * (0.5 + Math.random() * 1.5) : BRUSH_WIDTH;
  const pt    = { x: sx, y: sy, color, size };

  if (slot.lastTrailPt) {
    drawSegmentToInk(slot.inkCtx, slot.lastTrailPt.x, slot.lastTrailPt.y, sx, sy, color, size);
  }

  slot.currentStroke.push(pt);
  slot.lastTrailPt = pt;

  if (slot.currentStroke.length >= TRAIL_MAX_PTS) finishAndSpawnStroke(slot);
}

// ============================================================
// 14. STICKER SPAWN & OFFSCREEN CACHING
// ============================================================
function finishAndSpawnStroke(slot) {
  const stroke = slot.currentStroke;
  slot.currentStroke   = [];
  slot.lastTrailPt     = null;
  slot.activelyDrawing = false;
  slot.drawing         = false;
  slot.inkCtx.clearRect(0, 0, slot.inkCanvas.width, slot.inkCanvas.height);

  if (stroke.length < 4) return;

  const now = Date.now();
  if (slot.spawnLocked || now - slot.lastSpawnTime < SPAWN_COOLDOWN_MS) return;

  slot.spawnLocked   = true;
  slot.lastSpawnTime = now;

  const sticker = buildStickerFromStroke(stroke);
  if (sticker) stickers.push(sticker);

  playSpawnWhoosh();
  showStatus("🌸 It's alive~! ✨");

  setTimeout(() => { slot.spawnLocked = false; }, SPAWN_COOLDOWN_MS);
}

/**
 * Cache completed stroke into a lightweight offscreen sprite canvas ONCE.
 */
function buildStickerFromStroke(stroke) {
  if (!stroke.length) return null;

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of stroke) {
    if (p.x < minX) minX = p.x; if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y; if (p.y > maxY) maxY = p.y;
  }
  const PAD = 28;
  minX -= PAD; minY -= PAD; maxX += PAD; maxY += PAD;
  const W  = Math.max(maxX - minX, 1);
  const H  = Math.max(maxY - minY, 1);
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;

  const sprite  = document.createElement("canvas");
  sprite.width  = W;
  sprite.height = H;
  const sCtx    = sprite.getContext("2d");
  sCtx.lineCap  = "round";
  sCtx.lineJoin = "round";

  for (let i = 1; i < stroke.length; i++) {
    const p0  = stroke[i - 1], p1 = stroke[i];
    const lx0 = p0.x - minX, ly0 = p0.y - minY;
    const lx1 = p1.x - minX, ly1 = p1.y - minY;

    // Soft glow under-stroke
    sCtx.beginPath(); sCtx.moveTo(lx0, ly0); sCtx.lineTo(lx1, ly1);
    sCtx.strokeStyle = p1.color; sCtx.lineWidth = p1.size * GLOW_MULT;
    sCtx.globalAlpha = GLOW_ALPHA; sCtx.stroke();

    // Bright core
    sCtx.beginPath(); sCtx.moveTo(lx0, ly0); sCtx.lineTo(lx1, ly1);
    sCtx.strokeStyle = p1.color; sCtx.lineWidth = p1.size;
    sCtx.globalAlpha = 1; sCtx.stroke();
  }

  return {
    id:            ++stickerIdCounter,
    sprite,
    x:             cx,
    y:             cy,
    phase:         "popout",
    scale:         0.2,
    targetScale:   1.12,
    alpha:         0,
    bobOffset:     Math.random() * Math.PI * 2,
    floatSpeed:    0.6 + Math.random() * 0.4,
    sparklePhase:  0,
    squash:        1,
    eyeBlinkTimer: 60 + ((Math.random() * 120) | 0),
    eyeOpen:       true,
    particles:     [],
    alive:         true,
  };
}

// ============================================================
// 15. STICKER ANIMATION  (60fps render loop)
// ============================================================
function animateStickers() {
  stickerCtx.clearRect(0, 0, stickerCanvas.width, stickerCanvas.height);
  stickers = stickers.filter(s => s.alive);
  for (const s of stickers) {
    updateSticker(s);
    drawSticker(s);
  }
}

function updateSticker(s) {
  if (s.phase === "popout") {
    s.scale += (s.targetScale - s.scale) * 0.14;
    s.alpha  = Math.min(1, s.alpha + 0.09);
    if (s.scale > 0.9) {
      s.squash = 1 + 0.08 * Math.sin((s.scale - 0.9) * 50);
    }

    if (s.particles.length < MAX_PARTICLES && Math.random() < 0.35) {
      s.particles.push({
        x:     s.x + (Math.random() - 0.5) * 60,
        y:     s.y + (Math.random() - 0.5) * 60,
        hue:   (Math.random() * 360) | 0,
        r:     3 + Math.random() * 4,
        vy:    -1.5 - Math.random() * 2,
        alpha: 1,
      });
    }

    if (s.scale >= 1.09) {
      s.scale     = 1.05;
      s.phase     = "float";
      s.squash    = 1;
      s.particles = [];
    }
  } else {
    s.scale       += (1 - s.scale) * 0.08;
    s.bobOffset   += 0.03 * s.floatSpeed;
    s.y           += Math.sin(s.bobOffset) * 0.4;
    s.squash       = 1 + 0.04 * Math.sin(s.bobOffset * 2);
    s.sparklePhase = (s.sparklePhase + 0.05) % (Math.PI * 2);
    s.eyeBlinkTimer--;
    if (s.eyeBlinkTimer <= 0) {
      s.eyeOpen       = !s.eyeOpen;
      s.eyeBlinkTimer = s.eyeOpen ? (60 + ((Math.random() * 120) | 0)) : 5;
    }
  }

  for (const p of s.particles) {
    p.y    += p.vy;
    p.alpha = Math.max(0, p.alpha - 0.035);
  }
  s.particles = s.particles.filter(p => p.alpha > 0);
}

function drawSticker(s) {
  const ctx   = stickerCtx;
  const drawW = s.sprite.width  * s.scale;
  const drawH = s.sprite.height * s.scale * s.squash;

  ctx.save();
  ctx.globalAlpha = s.alpha;
  ctx.translate(s.x, s.y);

  // Lightweight 2.5D shadow (no shadowBlur)
  ctx.fillStyle = "rgba(100,60,140,0.12)";
  ctx.fillRect(-drawW / 2 + 6, -drawH / 2 + 10, drawW, drawH);

  // Blit cached sprite
  ctx.drawImage(s.sprite, -drawW / 2, -drawH / 2, drawW, drawH);

  if (s.phase === "float") {
    const r = Math.max(drawW, drawH) * 0.6 + 10;
    for (let i = 0; i < 8; i++) {
      const angle = (i / 8) * Math.PI * 2 + s.sparklePhase;
      const ss    = 0.6 + 0.4 * Math.sin(s.sparklePhase * 3 + i);
      ctx.beginPath();
      ctx.arc(Math.cos(angle) * r, Math.sin(angle) * r, 3 * ss, 0, Math.PI * 2);
      ctx.fillStyle   = `hsl(${(i * 45 + ((s.sparklePhase * 60) | 0)) % 360},80%,75%)`;
      ctx.globalAlpha = s.alpha * (0.5 + 0.5 * ss);
      ctx.fill();
    }
    ctx.globalAlpha = s.alpha;
    if (s.scale > 0.5) drawEyes(ctx, drawW, drawH, s.eyeOpen, s.scale);
  }

  ctx.restore();

  for (const p of s.particles) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
    ctx.fillStyle   = `hsl(${p.hue},85%,70%)`;
    ctx.globalAlpha = p.alpha;
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function drawEyes(ctx, drawW, drawH, open, scale) {
  const es = drawW * 0.22, ey = -drawH * 0.08, er = 5 * scale;
  for (const side of [-1, 1]) {
    const ex = side * es;
    if (open) {
      ctx.beginPath(); ctx.arc(ex, ey, er, 0, Math.PI * 2);
      ctx.fillStyle = "#443355"; ctx.fill();
      ctx.beginPath(); ctx.arc(ex + er * 0.3, ey - er * 0.3, er * 0.3, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,255,255,0.8)"; ctx.fill();
    } else {
      ctx.beginPath();
      ctx.moveTo(ex - er, ey);
      ctx.quadraticCurveTo(ex, ey + er * 0.6, ex + er, ey);
      ctx.strokeStyle = "#443355"; ctx.lineWidth = 2;
      ctx.globalAlpha = 1; ctx.stroke();
    }
  }
}

// ============================================================
// 16. TOOLBAR FINGER HOVER
// ============================================================
function checkToolbarHover() {
  const r = toolbar.getBoundingClientRect(), m = 30;
  let inside = false;
  for (const slot of handStates) {
    if (!slot.visible) continue;
    if (slot.sx >= r.left - m && slot.sx <= r.right + m &&
        slot.sy >= r.top  - m && slot.sy <= r.bottom + m) {
      inside = true;
      break;
    }
  }
  if (inside !== toolbarHovered) {
    toolbarHovered = inside;
    toolbar.style.transform = inside ? "translateY(-50%) scale(1.06)" : "translateY(-50%) scale(1)";
  }
}

// ============================================================
// 17. STABLE HAND-TO-SLOT ASSIGNMENT & PER-SLOT PROCESSING
// ============================================================
function assignHandsToSlots(landmarksList) {
  const slots = [null, null];
  const count = twoHandsMode ? Math.min(landmarksList.length, 2) : Math.min(landmarksList.length, 1);
  if (count === 0) return slots;

  if (!twoHandsMode || count === 1) {
    const L = landmarksList[0];
    if (!twoHandsMode) {
      slots[0] = L;
      return slots;
    }
    // 2-hands mode with 1 hand visible: match to closest active slot if one is visible
    const rx = (1 - L[8].x) * window.innerWidth;
    const ry = L[8].y * window.innerHeight;
    const s0 = handStates[0], s1 = handStates[1];
    if (s0.visible && s1.visible) {
      const d0 = Math.hypot(rx - s0.sx, ry - s0.sy);
      const d1 = Math.hypot(rx - s1.sx, ry - s1.sy);
      slots[d0 <= d1 ? 0 : 1] = L;
    } else if (s1.visible && !s0.visible) {
      slots[1] = L;
    } else {
      slots[0] = L;
    }
    return slots;
  }

  // 2 hands visible in 2-hands mode
  const L0 = landmarksList[0], L1 = landmarksList[1];
  const p0 = { x: (1 - L0[8].x) * window.innerWidth, y: L0[8].y * window.innerHeight };
  const p1 = { x: (1 - L1[8].x) * window.innerWidth, y: L1[8].y * window.innerHeight };
  const s0 = handStates[0], s1 = handStates[1];

  if (s0.visible && s1.visible) {
    // Keep temporal continuity by minimizing total travel distance
    const directCost  = Math.hypot(p0.x - s0.sx, p0.y - s0.sy) + Math.hypot(p1.x - s1.sx, p1.y - s1.sy);
    const swappedCost = Math.hypot(p0.x - s1.sx, p0.y - s1.sy) + Math.hypot(p1.x - s0.sx, p1.y - s0.sy);
    if (directCost <= swappedCost) {
      slots[0] = L0; slots[1] = L1;
    } else {
      slots[0] = L1; slots[1] = L0;
    }
  } else {
    // Initial assignment: leftmost hand on screen -> slot 0, rightmost -> slot 1
    if (p0.x <= p1.x) {
      slots[0] = L0; slots[1] = L1;
    } else {
      slots[0] = L1; slots[1] = L0;
    }
  }
  return slots;
}

function processHandSlot(slot, landmarks) {
  if (landmarks) {
    const rawX = (1 - landmarks[8].x) * window.innerWidth;
    const rawY = landmarks[8].y * window.innerHeight;

    if (slot.firstDetection) {
      slot.smoothX        = rawX;
      slot.smoothY        = rawY;
      slot.firstDetection = false;
    } else {
      slot.smoothX += (rawX - slot.smoothX) * LERP_FACTOR;
      slot.smoothY += (rawY - slot.smoothY) * LERP_FACTOR;
    }

    slot.sx      = slot.smoothX;
    slot.sy      = slot.smoothY;
    slot.visible = true;

    const pointing = !deleteMode && isPointingPose(landmarks);

    if (pointing) {
      slot.pointFrames++;
      slot.nonPointFrames = 0;

      if (!slot.activelyDrawing) {
        if (slot.pointFrames >= POINT_START_FRAMES) {
          slot.activelyDrawing = true;
          slot.lastTrailPt     = null;
          showStatus("✏️ Drawing…", 1200);
          addTrailPoint(slot, slot.smoothX, slot.smoothY);
          tickDrawingSound(landmarks[8].x);
        }
      } else {
        addTrailPoint(slot, slot.smoothX, slot.smoothY);
        tickDrawingSound(landmarks[8].x);
      }
    } else {
      slot.pointFrames = 0;
      if (slot.activelyDrawing) {
        slot.nonPointFrames++;
        if (slot.nonPointFrames >= STOP_DRAW_FRAMES) {
          finishAndSpawnStroke(slot);
          slot.nonPointFrames = 0;
        }
      }
    }

    slot.drawing = slot.activelyDrawing;

  } else {
    slot.visible        = false;
    slot.drawing        = false;
    slot.pointFrames    = 0;
    slot.firstDetection = true;

    if (slot.activelyDrawing) {
      slot.nonPointFrames++;
      if (slot.nonPointFrames >= STOP_DRAW_FRAMES) {
        finishAndSpawnStroke(slot);
        slot.nonPointFrames = 0;
      }
    }
  }
}

// ============================================================
// 18. DECOUPLED DETECTION LOOP
// ============================================================
function detectionLoop(timestamp) {
  requestAnimationFrame(detectionLoop);

  if (!handLandmarker || video.readyState < 2) return;
  if (video.currentTime === lastDetectTime) return;
  lastDetectTime = video.currentTime;

  detectCtx.drawImage(video, 0, 0, DETECT_W, DETECT_H);
  const results = handLandmarker.detectForVideo(detectCanvas, timestamp);
  const landmarksList = results.landmarks || [];

  const assigned = assignHandsToSlots(landmarksList);
  processHandSlot(handStates[0], assigned[0]);
  if (twoHandsMode) {
    processHandSlot(handStates[1], assigned[1]);
  }
  checkToolbarHover();
}

// ============================================================
// 19. 60FPS RENDER LOOP
// ============================================================
function renderLoop() {
  trailCtx.clearRect(0, 0, trailCanvas.width, trailCanvas.height);
  trailCtx.drawImage(handStates[0].inkCanvas, 0, 0);
  if (twoHandsMode) {
    trailCtx.drawImage(handStates[1].inkCanvas, 0, 0);
  }

  animateStickers();

  for (let i = 0; i < handStates.length; i++) {
    const slot = handStates[i];
    const show = slot.visible && (i === 0 || twoHandsMode);
    if (show) {
      slot.cursorEl.style.left = slot.sx + "px";
      slot.cursorEl.style.top  = slot.sy + "px";
      slot.cursorEl.classList.add("visible");
      slot.cursorEl.classList.toggle("drawing", slot.drawing);
    } else {
      slot.cursorEl.classList.remove("visible", "drawing");
    }
  }

  requestAnimationFrame(renderLoop);
}

// ============================================================
// 20. MOUSE / TOUCH FALLBACK  (desktop testing without camera)
// ============================================================
let _mouseDown = false;

trailCanvas.addEventListener("mousedown", e => {
  if (e.button !== 0 || deleteMode) return;
  const slot = handStates[0];
  _mouseDown           = true;
  slot.activelyDrawing = true;
  slot.lastTrailPt     = null;
  slot.visible         = true;
  slot.drawing         = true;
  slot.sx              = e.clientX;
  slot.sy              = e.clientY;
  addTrailPoint(slot, e.clientX, e.clientY);
});

trailCanvas.addEventListener("mousemove", e => {
  if (!_mouseDown) return;
  const slot = handStates[0];
  slot.sx = e.clientX; slot.sy = e.clientY;
  slot.visible = true; slot.drawing = true;
  addTrailPoint(slot, e.clientX, e.clientY);
  tickDrawingSound(e.clientX / window.innerWidth);
});

trailCanvas.addEventListener("mouseup", () => {
  if (!_mouseDown) return;
  const slot = handStates[0];
  _mouseDown   = false;
  slot.visible = false;
  slot.drawing = false;
  finishAndSpawnStroke(slot);
});

trailCanvas.addEventListener("mouseleave", () => {
  if (!_mouseDown) return;
  const slot = handStates[0];
  _mouseDown   = false;
  slot.visible = false;
  slot.drawing = false;
  finishAndSpawnStroke(slot);
});

trailCanvas.addEventListener("touchstart", e => {
  if (deleteMode) return;
  e.preventDefault();
  const slot = handStates[0];
  const t = e.touches[0];
  slot.activelyDrawing = true;
  slot.lastTrailPt     = null;
  slot.visible         = true;
  slot.drawing         = true;
  slot.sx              = t.clientX;
  slot.sy              = t.clientY;
  addTrailPoint(slot, t.clientX, t.clientY);
}, { passive: false });

trailCanvas.addEventListener("touchmove", e => {
  if (deleteMode) return;
  e.preventDefault();
  const slot = handStates[0];
  const t = e.touches[0];
  slot.sx = t.clientX; slot.sy = t.clientY;
  slot.visible = true; slot.drawing = true;
  addTrailPoint(slot, t.clientX, t.clientY);
  tickDrawingSound(t.clientX / window.innerWidth);
}, { passive: false });

trailCanvas.addEventListener("touchend", e => {
  if (deleteMode) return;
  e.preventDefault();
  const slot = handStates[0];
  slot.visible = false;
  slot.drawing = false;
  finishAndSpawnStroke(slot);
}, { passive: false });

// ============================================================
// 21. CAMERA START
// ============================================================
async function startCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await new Promise(res => { video.onloadedmetadata = res; });
    video.play();

    startOverlay.classList.add("hidden");
    gameArea.classList.remove("hidden");

    showStatus("🌸 Loading hand tracker…", 5000);
    await initMediaPipe();
    showStatus(
      twoHandsMode
        ? "🙌 2-Hands Mode ready! Point both index fingers to draw~"
        : "☝️ 1-Hand Mode ready! Point your index finger to draw~",
      4000
    );

    requestAnimationFrame(renderLoop);
    requestAnimationFrame(detectionLoop);

  } catch (err) {
    console.error("Camera error:", err);
    cameraError.classList.remove("hidden");
  }
}

// ============================================================
// 22. ENTRY POINT
// ============================================================
startBtn.addEventListener("click", () => {
  playButtonPop();
  startCamera();
});

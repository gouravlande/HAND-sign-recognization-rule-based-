# =============================================================================
#  Hand Sign Recognition — Symbol & Gesture Edition
#  Compatible: Python 3.9+, MediaPipe 0.10.30+, Windows / Mac / Linux
#
#  Install:
#      pip install opencv-python mediapipe pyttsx3
#
#  Run:
#      python project.py
#
#  Controls:
#      ESC    — quit
#      SPACE  — pause / resume
#      C      — clear word buffer
#      S      — speak the current word buffer
# =============================================================================

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import pyttsx3
import threading
import time
import os
import sys
import urllib.request
import urllib.error
import logging
import numpy as np

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# =============================================================================
#  CONFIGURATION
# =============================================================================
CAMERA_INDEX  = 0
FRAME_W       = 1280
FRAME_H       = 720
HOLD_SECONDS  = 1.0      # seconds to hold a sign before it registers
COOLDOWN      = 2.5      # seconds before same sign fires again
TTS_RATE      = 145
MODEL_PATH    = "hand_landmarker.task"
MODEL_URL     = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# =============================================================================
#  STEP 1 — Download model if missing
# =============================================================================
def ensure_model(path, url):
    if os.path.exists(path):
        return
    log.info("Downloading hand landmarker model (~9 MB) ...")
    try:
        urllib.request.urlretrieve(url, path)
        log.info("Model saved to: %s", path)
    except urllib.error.URLError as exc:
        log.error("Could not download model: %s", exc)
        sys.exit(1)

ensure_model(MODEL_PATH, MODEL_URL)

# =============================================================================
#  STEP 2 — Cross-platform TTS
# =============================================================================
class TTSEngine:
    def __init__(self, rate=TTS_RATE):
        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", rate)
        self._lock = threading.Lock()
        self._busy = False

    def speak(self, text):
        if self._busy:
            return
        def _run():
            self._busy = True
            with self._lock:
                self._engine.say(text)
                self._engine.runAndWait()
            self._busy = False
        threading.Thread(target=_run, daemon=True).start()

tts = TTSEngine()

# =============================================================================
#  STEP 3 — MediaPipe detector (Tasks API — works on 0.10.30+)
# =============================================================================
def build_detector(model_path):
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.55,
    )
    return mp_vision.HandLandmarker.create_from_options(options)

detector = build_detector(MODEL_PATH)

# =============================================================================
#  STEP 4 — Finger state detection
# =============================================================================
TIPS = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky tips
PIPS = [3, 6, 10, 14, 18]   # corresponding PIP knuckles

def finger_states(landmarks, is_right):
    """Returns (thumb, index, middle, ring, pinky) as 0/1."""
    tip_x = landmarks[4].x
    ip_x  = landmarks[3].x
    thumb = int(tip_x < ip_x) if is_right else int(tip_x > ip_x)
    rest  = [1 if landmarks[TIPS[i]].y < landmarks[PIPS[i]].y else 0
             for i in range(1, 5)]
    return (thumb, *rest)

def thumb_direction(landmarks, is_right):
    """Returns 'up', 'down', or 'side' based on thumb tip vs wrist."""
    tip_y  = landmarks[4].y
    wrist_y = landmarks[0].y
    tip_x  = landmarks[4].x
    wrist_x = landmarks[0].x
    dy = wrist_y - tip_y   # positive = tip is above wrist
    dx = abs(tip_x - wrist_x)
    if dy > 0.15 and dy > dx:
        return "up"
    elif dy < -0.15 and abs(dy) > dx:
        return "down"
    return "side"

# =============================================================================
#  STEP 5 — Gesture definitions
# =============================================================================
# Each gesture: (emoji, label, spoken_phrase, color_BGR, description)

GESTURES = {
    # ── Primary symbol gestures ───────────────────────────────────────────────

    # 👍 Thumbs Up — (thumb up, all others curled)
    "thumbs_up": {
        "emoji":   "👍",
        "label":   "THUMBS UP",
        "spoken":  "Good! Thumbs up!",
        "color":   (0, 210, 255),      # orange
        "desc":    "Good / OK / Yes",
        "fingers": (1, 0, 0, 0, 0),
        "thumb_dir": "up",
    },

    # 👎 Thumbs Down — (thumb down, all others curled)
    "thumbs_down": {
        "emoji":   "👎",
        "label":   "THUMBS DOWN",
        "spoken":  "No. Thumbs down.",
        "color":   (60, 60, 220),      # red-ish
        "desc":    "Bad / No / Reject",
        "fingers": (1, 0, 0, 0, 0),
        "thumb_dir": "down",
    },

    # ✌️ Peace / Victory — index + middle up
    "peace": {
        "emoji":   "✌️",
        "label":   "PEACE",
        "spoken":  "Peace! Victory!",
        "color":   (0, 230, 120),      # green
        "desc":    "Peace / Victory / 2",
        "fingers": (0, 1, 1, 0, 0),
        "thumb_dir": None,
    },

    # ✋ Open Palm / Stop — all 5 fingers extended
    "open_palm": {
        "emoji":   "✋",
        "label":   "STOP",
        "spoken":  "Stop! Open palm.",
        "color":   (255, 180, 0),      # blue
        "desc":    "Stop / Hello / Attention",
        "fingers": (1, 1, 1, 1, 1),
        "thumb_dir": None,
    },

    # 👊 Fist / Power — all fingers curled, thumb tucked
    "fist": {
        "emoji":   "👊",
        "label":   "FIST",
        "spoken":  "Fist bump! Power!",
        "color":   (180, 60, 60),      # dark blue
        "desc":    "Power / Unity / Greeting",
        "fingers": (0, 0, 0, 0, 0),
        "thumb_dir": "side",
    },

    # 🤙 Call Me — thumb + pinky extended
    "call_me": {
        "emoji":   "🤙",
        "label":   "CALL ME",
        "spoken":  "Call me!",
        "color":   (255, 100, 200),    # pink
        "desc":    "Call me / Relax / Chill",
        "fingers": (1, 0, 0, 0, 1),
        "thumb_dir": None,
    },

    # 👌 OK Sign — thumb + index form circle, others up
    "ok": {
        "emoji":   "👌",
        "label":   "OK",
        "spoken":  "OK! Perfect!",
        "color":   (0, 255, 200),      # teal
        "desc":    "OK / Perfect / Fine",
        "fingers": (1, 0, 1, 1, 1),
        "thumb_dir": None,
    },

    # ✊ Raised Fist — all curled, thumb out to side
    "raised_fist": {
        "emoji":   "✊",
        "label":   "POWER",
        "spoken":  "Strength! Solidarity!",
        "color":   (100, 50, 200),     # purple
        "desc":    "Protest / Solidarity / Strength",
        "fingers": (0, 0, 0, 0, 0),
        "thumb_dir": "up",
    },

    # 🖕 Middle Finger — middle only extended
    "middle_finger": {
        "emoji":   "🖕",
        "label":   "RUDE!",
        "spoken":  "That is very rude!",
        "color":   (0, 0, 200),        # red
        "desc":    "Offensive gesture",
        "fingers": (0, 0, 1, 0, 0),
        "thumb_dir": None,
    },

    # ── ASL letters ───────────────────────────────────────────────────────────
    "letter_L": {
        "emoji":   "L",
        "label":   "L",
        "spoken":  "L",
        "color":   (200, 200, 50),
        "desc":    "ASL Letter L",
        "fingers": (1, 1, 0, 0, 0),
        "thumb_dir": None,
    },
    "letter_B": {
        "emoji":   "B",
        "label":   "B",
        "spoken":  "B",
        "color":   (200, 200, 50),
        "desc":    "ASL Letter B",
        "fingers": (0, 1, 1, 1, 1),
        "thumb_dir": None,
    },
    "letter_I": {
        "emoji":   "I",
        "label":   "I",
        "spoken":  "I",
        "color":   (200, 200, 50),
        "desc":    "ASL Letter I",
        "fingers": (0, 0, 0, 0, 1),
        "thumb_dir": None,
    },
    "letter_W": {
        "emoji":   "W",
        "label":   "W",
        "spoken":  "W",
        "color":   (200, 200, 50),
        "desc":    "ASL Letter W",
        "fingers": (1, 1, 1, 1, 0),
        "thumb_dir": None,
    },
    "letter_R": {
        "emoji":   "R",
        "label":   "R",
        "spoken":  "R",
        "color":   (200, 200, 50),
        "desc":    "ASL Letter R",
        "fingers": (0, 1, 1, 1, 0),
        "thumb_dir": None,
    },
}

# ── Build fast lookup: finger_tuple → gesture_key ─────────────────────────────
# For gestures that don't need thumb direction, map finger tuple directly.
# Thumb-direction gestures share a finger tuple so we resolve them separately.

FINGER_MAP = {}   # (thumb,i,m,r,p) → gesture_key  (no thumb-dir needed)
THUMB_DIR_GESTURES = []  # gestures that need thumb direction check

for key, g in GESTURES.items():
    if g["thumb_dir"] is not None:
        THUMB_DIR_GESTURES.append(key)
    else:
        ftuple = g["fingers"]
        if ftuple not in FINGER_MAP:
            FINGER_MAP[ftuple] = key

def resolve_gesture(fingers, landmarks, is_right):
    """Return gesture key or None."""
    # Check thumb-direction gestures first (they share finger patterns)
    tdir = thumb_direction(landmarks, is_right)
    for key in THUMB_DIR_GESTURES:
        g = GESTURES[key]
        if g["fingers"] == fingers and g["thumb_dir"] == tdir:
            return key

    # Fall back to plain finger map
    return FINGER_MAP.get(fingers)

# =============================================================================
#  STEP 6 — Hand skeleton renderer
# =============================================================================
CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]

def draw_hand(frame, landmarks, W, H, color=(0, 210, 110)):
    pts = [(int(l.x * W), int(l.y * H)) for l in landmarks]
    for a, b in CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for i, (x, y) in enumerate(pts):
        r = 7 if i in TIPS else 4
        cv2.circle(frame, (x, y), r, (255, 255, 255), -1)
        cv2.circle(frame, (x, y), r, color, 2)

# =============================================================================
#  STEP 7 — Render emoji as text fallback (OpenCV can't render emoji natively)
#  We use a Unicode-safe putText substitute — works for ASCII labels + emoji
#  by drawing the emoji description instead when PIL is unavailable.
# =============================================================================
try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
    log.info("Pillow found — emoji rendering enabled.")
except ImportError:
    PIL_AVAILABLE = False
    log.info("Pillow not found — using text labels. Install with: pip install Pillow")

def put_emoji(frame, text, pos, size=80):
    """Draw emoji (or fallback label) onto a cv2 frame."""
    if not PIL_AVAILABLE:
        # Fallback: just draw the label text in OpenCV
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_DUPLEX,
                    2.5, (255, 255, 255), 4)
        return

    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(pil_img)
    try:
        # Try to use a system font that supports emoji
        font_candidates = [
            "seguiemj.ttf",          # Windows Segoe UI Emoji
            "AppleColorEmoji.ttf",   # macOS
            "NotoColorEmoji.ttf",    # Linux
        ]
        font = None
        for fc in font_candidates:
            try:
                font = ImageFont.truetype(fc, size)
                break
            except (IOError, OSError):
                continue
        if font is None:
            font = ImageFont.load_default()
        draw.text(pos, text, font=font, embedded_color=True)
    except Exception:
        draw.text(pos, text, fill=(255, 255, 255))

    result = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    np.copyto(frame, result)

# =============================================================================
#  STEP 8 — UI drawing helpers
# =============================================================================
FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_PLAIN = cv2.FONT_HERSHEY_SIMPLEX

def draw_top_bar(frame, W, paused):
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (W, 90), (10, 10, 10), -1)
    cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)
    status = "  ⏸ PAUSED" if paused else ""
    cv2.putText(frame, f"HAND SIGN RECOGNITION{status}",
                (20, 44), FONT, 1.0, (220, 200, 0), 2)
    cv2.putText(frame,
                "Hold sign steady to speak  |  SPACE=pause  C=clear  S=speak  ESC=quit",
                (20, 74), FONT_PLAIN, 0.46, (150, 150, 150), 1)

def draw_gesture_panel(frame, gesture_key, W):
    if gesture_key is None:
        return
    g     = GESTURES[gesture_key]
    color = g["color"]
    label = g["label"]
    desc  = g["desc"]
    emoji = g["emoji"]

    # Background panel top-right
    px, py = W - 310, 100
    ov = frame.copy()
    cv2.rectangle(ov, (px - 10, py - 10), (W - 10, py + 160), (20, 20, 20), -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (px - 10, py - 10), (W - 10, py + 160), color, 2)

    # Emoji / symbol
    put_emoji(frame, emoji, (px, py - 5), size=72)

    # Label
    cv2.putText(frame, label, (px, py + 90), FONT, 0.85, color, 2)

    # Description
    cv2.putText(frame, desc, (px, py + 120), FONT_PLAIN, 0.52, (180, 180, 180), 1)

def draw_finger_bar(frame, states, H):
    names = ["Thumb", "Index", "Mid", "Ring", "Pinky"]
    for fi, (n, v) in enumerate(zip(names, states)):
        color = (0, 200, 80) if v else (45, 45, 45)
        bx = 20 + fi * 74
        cv2.rectangle(frame, (bx, H - 85), (bx + 62, H - 33), color, -1)
        cv2.rectangle(frame, (bx, H - 85), (bx + 62, H - 33), (80, 80, 80), 1)
        cv2.putText(frame, n, (bx + 5, H - 40),
                    FONT_PLAIN, 0.38, (255, 255, 255), 1)

def draw_hold_bar(frame, held, W, H, color):
    pct    = min(held / HOLD_SECONDS, 1.0)
    blen   = 340
    filled = int(pct * blen)
    bx     = W // 2 - blen // 2
    cv2.rectangle(frame, (bx, H - 28), (bx + blen, H - 10), (35, 35, 35), -1)
    cv2.rectangle(frame, (bx, H - 28), (bx + filled, H - 10), color, -1)
    cv2.rectangle(frame, (bx, H - 28), (bx + blen, H - 10), (160, 160, 160), 1)

def draw_word_buffer(frame, word, last, H):
    cv2.putText(frame, f"Buffer: {word}_",
                (20, H - 105), FONT, 0.7, (200, 140, 255), 1)
    if last:
        cv2.putText(frame, f"Last: {last}",
                    (20, H - 135), FONT_PLAIN, 0.52, (130, 130, 200), 1)

# =============================================================================
#  STEP 9 — Gesture legend panel (left side)
# =============================================================================
LEGEND = [
    ("👍", "Thumbs Up",   "Good / Yes"),
    ("👎", "Thumbs Down", "No / Bad"),
    ("✌️",  "Peace",       "Victory / 2"),
    ("✋", "Open Palm",   "Stop / Hello"),
    ("👊", "Fist",        "Power / Unity"),
    ("🤙", "Call Me",     "Phone / Chill"),
    ("👌", "OK",          "Perfect / Fine"),
    ("✊", "Power Fist",  "Solidarity"),
    ("🖕", "Middle",      "Rude!"),
]

def draw_legend(frame):
    ov = frame.copy()
    cv2.rectangle(ov, (0, 90), (220, 90 + len(LEGEND) * 36 + 16),
                  (12, 12, 12), -1)
    cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)
    cv2.putText(frame, "GESTURES", (8, 110), FONT_PLAIN, 0.48, (180, 180, 180), 1)
    for i, (emoji, name, meaning) in enumerate(LEGEND):
        y = 130 + i * 36
        cv2.putText(frame, f"{name}: {meaning}",
                    (10, y), FONT_PLAIN, 0.4, (200, 200, 200), 1)

# =============================================================================
#  STEP 10 — Main loop
# =============================================================================
def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log.error("Cannot open camera index %d. Change CAMERA_INDEX.", CAMERA_INDEX)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    candidate      = None
    candidate_time = 0.0
    last_spoken    = ""
    last_time      = 0.0
    word_buffer    = ""
    paused         = False
    frame_ts       = 0

    log.info("Running — press ESC in the video window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame    = cv2.flip(frame, 1)
        H, W     = frame.shape[:2]
        frame_ts += 33

        gesture_key = None
        fingers     = None

        # ── Detection ─────────────────────────────────────────────────────
        if not paused:
            try:
                rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(mp_img, frame_ts)
            except Exception as exc:
                log.warning("Detection error: %s", exc)
                result = None

            if result and result.hand_landmarks:
                lms        = result.hand_landmarks[0]
                handedness = result.handedness[0][0].display_name
                is_right   = (handedness == "Right")

                fingers     = finger_states(lms, is_right)
                gesture_key = resolve_gesture(fingers, lms, is_right)
                color       = GESTURES[gesture_key]["color"] if gesture_key else (0, 210, 110)

                draw_hand(frame, lms, W, H, color)
                draw_finger_bar(frame, fingers, H)

        # ── Hold-to-speak ─────────────────────────────────────────────────
        now = time.time()
        if gesture_key:
            g = GESTURES[gesture_key]
            if gesture_key == candidate:
                held = now - candidate_time
                draw_hold_bar(frame, held, W, H, g["color"])

                if held >= HOLD_SECONDS:
                    if gesture_key != last_spoken or now - last_time > COOLDOWN:
                        tts.speak(g["spoken"])
                        word_buffer += g["emoji"] + " "
                        last_spoken  = gesture_key
                        last_time    = now
            else:
                candidate      = gesture_key
                candidate_time = now
        else:
            candidate = None

        # ── UI ────────────────────────────────────────────────────────────
        draw_top_bar(frame, W, paused)
        draw_legend(frame)
        draw_gesture_panel(frame, gesture_key, W)
        draw_word_buffer(frame, word_buffer, last_spoken, H)

        cv2.imshow("Hand Sign Recognition", frame)

        # ── Keys ──────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if   key == 27:                          # ESC
            break
        elif key == 32:                          # SPACE
            paused = not paused
            candidate = None
        elif key in (ord('c'), ord('C')):        # C — clear
            word_buffer = ""
        elif key in (ord('s'), ord('S')):        # S — speak buffer
            if word_buffer:
                tts.speak(word_buffer)

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    log.info("Goodbye.")


if __name__ == "__main__":
    main()

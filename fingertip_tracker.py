import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import os
import time

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.4,
    running_mode=vision.RunningMode.VIDEO,
)
detector = vision.HandLandmarker.create_from_options(options)

# ── Gesture detection ────────────────────────────────────────────────────────

def finger_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y

def classify_gesture(lm):
    idx   = finger_up(lm,  8,  6)
    mid   = finger_up(lm, 12, 10)
    ring  = finger_up(lm, 16, 14)
    pinky = finger_up(lm, 20, 18)
    n = sum([idx, mid, ring, pinky])
    if n == 0:                                      return "fist"
    if idx and mid and not ring and not pinky:      return "peace"
    if idx and not mid and not ring and not pinky:  return "index"
    if n == 4:                                      return "open"
    return "other"

# ── Precomputed assets ───────────────────────────────────────────────────────

# 4×4 Bayer ordered dither matrix
_BAYER = np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) * (255.0 / 16.0)

_ripple_cache = {}   # (h,w) -> (y_idx, x_idx)

def _get_ripple_grid(h, w):
    key = (h, w)
    if key not in _ripple_cache:
        y_idx, x_idx = np.mgrid[0:h, 0:w]
        _ripple_cache[key] = (y_idx.astype(np.float32), x_idx.astype(np.float32))
    return _ripple_cache[key]

# ── Filters ──────────────────────────────────────────────────────────────────

def filter_dither(frame):
    """1-bit ordered (Bayer) dither — stark black-and-white stipple."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    bayer = np.tile(_BAYER, (h // 4 + 1, w // 4 + 1))[:h, :w]
    mono  = (gray > bayer).astype(np.uint8) * 255
    return cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)


def filter_vhs(frame):
    """VHS tape — chromatic aberration, scanlines, noise, chroma bleed."""
    b, g, r = cv2.split(frame.copy())

    # Lateral RGB channel shift
    shift = 9
    r = np.roll(r,  shift, axis=1)
    b = np.roll(b, -shift, axis=1)
    out = cv2.merge([b, g, r])

    # Scanlines every 3 rows
    out[::3] = (out[::3].astype(np.float32) * 0.50).astype(np.uint8)

    # Tape grain
    noise = np.random.randint(0, 35, out.shape, dtype=np.uint8)
    out = cv2.add(out, noise)

    # Horizontal chroma bleed (blur only Cr/Cb)
    ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 1] = cv2.blur(ycrcb[:, :, 1], (1, 22))
    ycrcb[:, :, 2] = cv2.blur(ycrcb[:, :, 2], (1, 22))
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def filter_spotlight(frame, tip_pos):
    """Hard vignette, circular spotlight following the index fingertip."""
    h, w   = frame.shape[:2]
    dark   = (frame.astype(np.float32) * 0.06)

    if not tip_pos:
        return dark.astype(np.uint8)

    cx, cy = tip_pos
    r_inner, r_outer = 180, 300

    y_g, x_g = np.ogrid[:h, :w]
    dist  = np.sqrt((x_g - cx).astype(np.float32) ** 2 +
                    (y_g - cy).astype(np.float32) ** 2)
    mask  = np.clip((r_outer - dist) / (r_outer - r_inner), 0.0, 1.0)
    mask  = mask[:, :, np.newaxis]

    out = frame.astype(np.float32) * mask + dark * (1.0 - mask)
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Small bright crosshair at exact tip
    cv2.circle(out, tip_pos, 6, (255, 255, 255), -1)
    cv2.circle(out, tip_pos, 8, (200, 200, 200),  1)
    return out


def filter_ripple(frame, t):
    """Sinusoidal displacement-map water ripple."""
    h, w   = frame.shape[:2]
    y_idx, x_idx = _get_ripple_grid(h, w)

    amp = 12.0
    map_x = np.clip(x_idx + amp * np.sin(y_idx * 0.045 + t * 3.2), 0, w - 1)
    map_y = np.clip(y_idx + amp * np.sin(x_idx * 0.045 + t * 2.7), 0, h - 1)

    return cv2.remap(frame, map_x, map_y,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

# ── HUD ──────────────────────────────────────────────────────────────────────

GESTURE_META = {
    "fist":  {"label": "FIST",       "color": (80,  80,  220), "desc": "Dither"},
    "peace": {"label": "PEACE  \u270c","color": (80,  220, 80),  "desc": "VHS + Chromatic Aberration"},
    "index": {"label": "INDEX  \u261d","color": (220, 200, 60),  "desc": "Spotlight"},
    "open":  {"label": "OPEN HAND",  "color": (60,  180, 220),  "desc": "Water Ripple"},
    "other": {"label": "...",        "color": (160, 160, 160),  "desc": "No filter"},
    None:    {"label": "No hand",    "color": (100, 100, 100),  "desc": "Show your hand"},
}

def draw_hud(frame, gesture):
    h, w = frame.shape[:2]
    meta  = GESTURE_META.get(gesture, GESTURE_META[None])
    color = meta["color"]

    banner_h = 68
    roi = frame[h - banner_h:].astype(np.float32)
    roi  = (roi * 0.35 + np.full_like(roi, 18)).astype(np.uint8)
    frame[h - banner_h:] = roi

    cv2.putText(frame, meta["label"],
                (24, h - banner_h + 44),
                cv2.FONT_HERSHEY_DUPLEX, 1.25, (0, 0, 0), 5)
    cv2.putText(frame, meta["label"],
                (24, h - banner_h + 44),
                cv2.FONT_HERSHEY_DUPLEX, 1.25, color, 2)

    cv2.putText(frame, meta["desc"],
                (w - 420, h - banner_h + 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (180, 180, 180), 1)

    cv2.putText(frame, "ESC to quit",
                (w - 175, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 150, 150), 1)

    cv2.rectangle(frame, (0, h - banner_h), (6, h), color, -1)
    return frame

# ── Main loop ────────────────────────────────────────────────────────────────

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

WINDOW = "Gesture Filter"
cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

ts      = 0
t_start = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    ts += 33
    result = detector.detect_for_video(mp_img, ts)

    gesture = None
    tip_pos = None
    if result.hand_landmarks:
        lm      = result.hand_landmarks[0]
        gesture = classify_gesture(lm)
        tip_pos = (int(lm[8].x * w), int(lm[8].y * h))

    t = time.time() - t_start

    if   gesture == "fist":  frame = filter_dither(frame)
    elif gesture == "peace": frame = filter_vhs(frame)
    elif gesture == "index": frame = filter_spotlight(frame, tip_pos)
    elif gesture == "open":  frame = filter_ripple(frame, t)

    # White dot on tip for dither / vhs / ripple
    if tip_pos and gesture in ("fist", "peace", "open"):
        cv2.circle(frame, tip_pos, 22, (0,   0,   0),   -1)
        cv2.circle(frame, tip_pos, 18, (255, 255, 255),  -1)

    frame = draw_hud(frame, gesture)
    cv2.imshow(WINDOW, frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
detector.close()
cv2.destroyAllWindows()

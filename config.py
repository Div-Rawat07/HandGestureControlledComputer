"""Central configuration for the Hand Gesture Controlled Computer.

Every tunable number lives here so you can adjust behaviour without
touching the logic in the other modules.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# Based on this file's location, NOT on the terminal's current directory.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "hand_landmarker.task"

# --------------------------------------------------------------------------
# Camera / window
# --------------------------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_WIDTH = 480
CAMERA_HEIGHT = 360
CAMERA_BUFFER_SIZE = 1
MAX_CONSECUTIVE_FRAME_FAILURES = 30   # dropped frames in a row before giving up
WINDOW_NAME = "Hand Gesture Controlled Computer"
QUIT_KEYS = (ord("q"), ord("Q"))

# --------------------------------------------------------------------------
# MediaPipe
# --------------------------------------------------------------------------
NUM_HANDS = 1

# --------------------------------------------------------------------------
# Pinch detection (distances are in normalised image coordinates)
# --------------------------------------------------------------------------
PINCH_START_DISTANCE = 0.045     # closer than this = pinch begins
PINCH_RELEASE_DISTANCE = 0.065   # farther than this = pinch released (hysteresis)

# NEW (Bug 6): while a thumb/finger distance is below this value the cursor
# is frozen, so it does not drift while you close your fingers for a click.
# Must be between PINCH_START_DISTANCE and PINCH_RELEASE_DISTANCE.
CLICK_FREEZE_DISTANCE = 0.055

DOUBLE_PINCH_WINDOW = 0.40       # seconds allowed between two pinches
RIGHT_CLICK_COOLDOWN = 0.35      # seconds

# --------------------------------------------------------------------------
# Scrolling
# --------------------------------------------------------------------------
SCROLL_COOLDOWN = 0.12           # seconds between scroll steps
SCROLL_THRESHOLD = 0.025         # ACCUMULATED hand movement needed per step
SCROLL_AMOUNT = 30               # amount passed to pyautogui.scroll()
# NEW (Bug 8): the two-finger pose must be held this long before movement
# counts, so entering scroll mode never causes an accidental scroll.
SCROLL_ENTER_DELAY = 0.15        # seconds

# --------------------------------------------------------------------------
# Pause / resume
# --------------------------------------------------------------------------
PAUSE_HOLD_SECONDS = 1.0         # open palm must be held this long
PAUSE_COOLDOWN = 1.5             # minimum seconds between two toggles

# --------------------------------------------------------------------------
# Cursor
# --------------------------------------------------------------------------
CURSOR_SMOOTHING = 0.3           # 0..1, higher = faster but shakier
CURSOR_DEADZONE_PIXELS = 2.0     # ignore moves smaller than this (Bug 7)
# Keep the cursor this many pixels away from every screen edge so it can
# never reach PyAutoGUI's (0, 0) fail-safe corner (Bug 1).
CURSOR_EDGE_MARGIN = 2

# --------------------------------------------------------------------------
# PyAutoGUI
# --------------------------------------------------------------------------
PYAUTOGUI_PAUSE = 0              # default 0.1s sleep after EVERY call (Bug 9)
DOUBLE_CLICK_INTERVAL = 0.12     # unchanged from the original code

# --------------------------------------------------------------------------
# On-screen text
# --------------------------------------------------------------------------
LANDMARK_COLOR = (0, 255, 0)
STATUS_COLOR_ACTIVE = (0, 255, 0)
STATUS_COLOR_PAUSED = (0, 0, 255)

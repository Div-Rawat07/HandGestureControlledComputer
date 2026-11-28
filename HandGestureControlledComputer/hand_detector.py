"""MediaPipe hand detection, landmark extraction and finger helpers.

The helper functions at the top only need objects that have ``.x`` and ``.y``
attributes, so they can be unit-tested without a camera or MediaPipe.
MediaPipe / OpenCV are imported lazily inside ``HandDetector``.
"""

import math
from collections import namedtuple

import config

FingerStates = namedtuple(
    "FingerStates", ["thumb_up", "index_up", "middle_up", "ring_up", "pinky_up"]
)


# --------------------------------------------------------------------------
# Finger-position helpers (moved unchanged from the original file)
# --------------------------------------------------------------------------
def pinch_distance(hand_landmarks, finger_tip):
    """Distance between thumb tip (4) and another fingertip."""
    thumb = hand_landmarks[4]
    finger = hand_landmarks[finger_tip]
    return math.sqrt((thumb.x - finger.x) ** 2 + (thumb.y - finger.y) ** 2)


def is_finger_up(hand_landmarks, tip, pip):
    return hand_landmarks[tip].y < hand_landmarks[pip].y


def is_thumb_up(hand_landmarks):
    return hand_landmarks[4].x > hand_landmarks[3].x


def get_finger_states(hand_landmarks):
    """Return which fingers are raised."""
    return FingerStates(
        thumb_up=is_thumb_up(hand_landmarks),
        index_up=is_finger_up(hand_landmarks, 8, 6),
        middle_up=is_finger_up(hand_landmarks, 12, 10),
        ring_up=is_finger_up(hand_landmarks, 16, 14),
        pinky_up=is_finger_up(hand_landmarks, 20, 18),
    )


def detect_gesture(thumb_up, index_up, middle_up, ring_up, pinky_up):
    """Name the hand pose (used for display / debugging)."""
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "POINTING"
    elif not index_up and not middle_up and not ring_up and not pinky_up:
        return "FIST"
    elif index_up and middle_up and ring_up and pinky_up:
        return "OPEN HAND"
    elif index_up and middle_up and not ring_up and not pinky_up:
        return "TWO FINGERS"
    return "UNKNOWN"


# --------------------------------------------------------------------------
# MediaPipe wrapper
# --------------------------------------------------------------------------
class HandDetector:
    """Wraps the MediaPipe HandLandmarker (IMAGE mode, as before)."""

    def __init__(self, model_path=None, num_hands=config.NUM_HANDS):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_path = model_path or config.MODEL_PATH
        if not model_path.exists():
            raise FileNotFoundError(f"Hand model not found: {model_path}")

        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options, num_hands=num_hands
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr_frame):
        """Return the first hand's 21 landmarks, or None if no hand."""
        import cv2

        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=rgb_frame
        )
        results = self._landmarker.detect(mp_image)
        if results.hand_landmarks:
            return results.hand_landmarks[0]
        return None

    @staticmethod
    def draw_landmarks(frame, hand_landmarks):
        """Draw a green dot on every landmark."""
        import cv2

        h, w = frame.shape[:2]
        for landmark in hand_landmarks:
            cv2.circle(
                frame,
                (int(landmark.x * w), int(landmark.y * h)),
                3,
                config.LANDMARK_COLOR,
                -1,
            )

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

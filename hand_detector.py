import cv2
import mediapipe as mp
import pyautogui
import time
import math

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Screen size
screen_width, screen_height = pyautogui.size()
print("Screen:", screen_width, screen_height)

# Safety: avoid PyAutoGUI's corner fail-safe being disabled.
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.02


# Pinch hysteresis helps prevent flickering near the threshold.
PINCH_START_DISTANCE = 0.045
PINCH_RELEASE_DISTANCE = 0.065
DOUBLE_PINCH_WINDOW = 0.40  # seconds allowed between two separate pinches
RIGHT_CLICK_COOLDOWN = 0.35
SCROLL_COOLDOWN = 0.12
SCROLL_THRESHOLD = 0.025


def pinch_distance(hand_landmarks, finger_tip):
    """Distance between thumb tip and another fingertip."""
    thumb = hand_landmarks[4]
    finger = hand_landmarks[finger_tip]
    return math.sqrt(
        (thumb.x - finger.x) ** 2 +
        (thumb.y - finger.y) ** 2
    )


def is_finger_up(hand_landmarks, tip, pip):
    return hand_landmarks[tip].y < hand_landmarks[pip].y


def is_thumb_up(hand_landmarks):
    return hand_landmarks[4].x > hand_landmarks[3].x


def detect_gesture(thumb_up, index_up, middle_up, ring_up, pinky_up):
    if index_up and not middle_up and not ring_up and not pinky_up:
        return "POINTING"
    elif not index_up and not middle_up and not ring_up and not pinky_up:
        return "FIST"
    elif index_up and middle_up and ring_up and pinky_up:
        return "OPEN HAND"
    elif index_up and middle_up and not ring_up and not pinky_up:
        return "TWO FINGERS"
    return "UNKNOWN"


# MediaPipe hand landmark model
MODEL_PATH = "hand_landmarker.task"
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
detector = vision.HandLandmarker.create_from_options(options)


# Webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    detector.close()
    print("Error: Could not access webcam.")
    raise SystemExit(1)

# Mouse movement state
prev_x = None
prev_y = None
smoothness = 0.3

# Pinch/click state
left_pinching = False
right_pinching = False
pending_single_click = False
last_index_pinch_time = None
last_right_click_time = 0.0

# Scroll state
prev_scroll_y = None
last_scroll_time = 0.0

# Pause/resume: hold an open hand for 1 second
paused = False
pause_gesture_start = None
last_pause_toggle = 0.0
pause_hold_seconds = 1.0
pause_cooldown = 1.5

try:
    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to access webcam.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )
        results = detector.detect(mp_image)
        now = time.time()
        status_text = "PAUSED" if paused else "ACTIVE"

        if results.hand_landmarks:
            hand_landmarks = results.hand_landmarks[0]

            # Draw landmarks
            h, w, _ = frame.shape
            for landmark in hand_landmarks:
                x = int(landmark.x * w)
                y = int(landmark.y * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

            index_tip = hand_landmarks[8]
            index_up = is_finger_up(hand_landmarks, 8, 6)
            middle_up = is_finger_up(hand_landmarks, 12, 10)
            ring_up = is_finger_up(hand_landmarks, 16, 14)
            pinky_up = is_finger_up(hand_landmarks, 20, 18)
            thumb_up = is_thumb_up(hand_landmarks)

            # Open palm toggles pause/resume when held.
            open_palm = index_up and middle_up and ring_up and pinky_up
            if open_palm:
                if pause_gesture_start is None:
                    pause_gesture_start = now
                if (
                    now - pause_gesture_start >= pause_hold_seconds
                    and now - last_pause_toggle >= pause_cooldown
                ):
                    paused = not paused
                    last_pause_toggle = now
                    pause_gesture_start = None
                    left_pinching = False
                    right_pinching = False
                    pending_single_click = False
                    last_index_pinch_time = None
                    prev_scroll_y = None
                    prev_x = None
                    prev_y = None
                    if paused:
                        pyautogui.mouseUp()
            else:
                pause_gesture_start = None

            if not paused:
                # Thumb + index pinch. A single pinch waits briefly so a second
                # pinch can be interpreted as a double-click.
                index_distance = pinch_distance(hand_landmarks, 8)
                click_started = index_distance < PINCH_START_DISTANCE
                click_released = index_distance > PINCH_RELEASE_DISTANCE

                # Count a new pinch only after the previous pinch has released.
                # Check for the second pinch BEFORE expiring the first-click timer.
                if click_started and not left_pinching:
                    if (
                        pending_single_click
                        and last_index_pinch_time is not None
                        and now - last_index_pinch_time <= DOUBLE_PINCH_WINDOW
                    ):
                        # A second separate pinch arrived in time: double-click.
                        pyautogui.doubleClick(interval=0.12)
                        pending_single_click = False
                        last_index_pinch_time = None
                    else:
                        # If an earlier click timed out, finish it before
                        # starting a fresh click sequence.
                        if pending_single_click:
                            pyautogui.click()

                        # First pinch: wait for a possible second pinch.
                        pending_single_click = True
                        last_index_pinch_time = now

                    left_pinching = True

                elif click_released:
                    left_pinching = False

                # If no second pinch arrives before the window expires,
                # perform a single-click.
                if (
                    pending_single_click
                    and last_index_pinch_time is not None
                    and now - last_index_pinch_time > DOUBLE_PINCH_WINDOW
                ):
                    pyautogui.click()
                    pending_single_click = False
                    last_index_pinch_time = None

                # Right-click: thumb + middle pinch, with release hysteresis and cooldown.
                middle_distance = pinch_distance(hand_landmarks, 12)
                right_started = middle_distance < PINCH_START_DISTANCE
                right_released = middle_distance > PINCH_RELEASE_DISTANCE
                if right_started and not right_pinching and now - last_right_click_time >= RIGHT_CLICK_COOLDOWN:
                    pyautogui.rightClick()
                    last_right_click_time = now
                    right_pinching = True
                elif right_released:
                    right_pinching = False

                # Move mouse only when pointing; clamp coordinates to screen bounds.
                pointing = (
                    index_up and not middle_up and
                    not ring_up and not pinky_up and
                    not click_started
                )
                if pointing:
                    mouse_x = max(0, min(screen_width - 1, int(index_tip.x * screen_width)))
                    mouse_y = max(0, min(screen_height - 1, int(index_tip.y * screen_height)))
                    if prev_x is None or prev_y is None:
                        smooth_x, smooth_y = mouse_x, mouse_y
                    else:
                        smooth_x = int(prev_x + (mouse_x - prev_x) * smoothness)
                        smooth_y = int(prev_y + (mouse_y - prev_y) * smoothness)
                    pyautogui.moveTo(smooth_x, smooth_y)
                    prev_x, prev_y = smooth_x, smooth_y
                elif not index_up:
                    prev_x = None
                    prev_y = None

                # Scroll: index + middle fingers raised, with a small cooldown.
                scroll_mode = (
                    index_up and middle_up and
                    not ring_up and not pinky_up
                )
                if scroll_mode:
                    current_y = (hand_landmarks[8].y + hand_landmarks[12].y) / 2
                    if prev_scroll_y is not None and now - last_scroll_time >= SCROLL_COOLDOWN:
                        movement = prev_scroll_y - current_y
                        if movement > SCROLL_THRESHOLD:
                            pyautogui.scroll(30)
                            last_scroll_time = now
                        elif movement < -SCROLL_THRESHOLD:
                            pyautogui.scroll(-30)
                            last_scroll_time = now
                    prev_scroll_y = current_y
                else:
                    prev_scroll_y = None

                status_text = "ACTIVE - open palm to pause"
            else:
                status_text = "PAUSED - hold open palm to resume"

        else:
            # Reset gesture states when the hand is lost, preventing stale
            # pinch states from blocking the next gesture.
            pause_gesture_start = None
            left_pinching = False
            right_pinching = False
            pending_single_click = False
            last_index_pinch_time = None
            prev_scroll_y = None
            prev_x = None
            prev_y = None
            status_text = "PAUSED - show hand" if paused else "ACTIVE - show hand"

        cv2.putText(
            frame, status_text, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (0, 0, 255) if paused else (0, 255, 0), 2
        )
        cv2.imshow("Hand Gesture Controlled Computer", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    pyautogui.mouseUp()
    cap.release()
    cv2.destroyAllWindows()
    detector.close()

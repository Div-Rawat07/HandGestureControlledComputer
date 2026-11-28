"""Application: webcam, main loop, display window and cleanup."""

import cv2

import config
from gestures import GestureRecognizer
from hand_detector import HandDetector
from mouse_controller import MouseController


class CameraError(RuntimeError):
    """The webcam could not be opened or stopped delivering frames."""


def open_camera():
    """Open the webcam or raise CameraError (Bug 10)."""
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        raise CameraError("Could not access webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, config.CAMERA_BUFFER_SIZE)
    return cap


def release_resources(steps):
    """Run every cleanup step; one failing step never skips the others.

    ``steps`` is a list of (name, callable) pairs.
    """
    for name, step in steps:
        try:
            step()
        except Exception as exc:
            print(f"Warning: cleanup step '{name}' failed: {exc}")


class GestureApp:
    def __init__(self, camera=None, detector=None, mouse=None, recognizer=None):
        # Anything passed in is used as-is (handy for testing); anything
        # missing is created in run().
        self.camera = camera
        self.detector = detector
        self.mouse = mouse
        self.recognizer = recognizer or GestureRecognizer()
        self._window_shown = False

    # ------------------------------------------------------------------
    def run(self):
        """Run until the user quits. Returns a process exit code."""
        exit_code = 0
        try:
            self._open_resources()
            exit_code = self._main_loop()
        except KeyboardInterrupt:
            print("Interrupted by user.")
        finally:
            self._cleanup()
        return exit_code

    def _open_resources(self):
        if self.mouse is None:
            self.mouse = MouseController()
        if self.detector is None:
            self.detector = HandDetector()
        if self.camera is None:
            self.camera = open_camera()

    def _cleanup(self):
        steps = []
        if self.mouse is not None:
            steps.append(("mouse", self.mouse.shutdown))
        if self.camera is not None:
            steps.append(("webcam", self.camera.release))
        steps.append(("OpenCV windows", cv2.destroyAllWindows))
        if self.detector is not None:
            steps.append(("MediaPipe detector", self.detector.close))
        release_resources(steps)

    # ------------------------------------------------------------------
    def _main_loop(self):
        failures = 0
        while True:
            success, frame = self.camera.read()
            if not success or frame is None:
                # Dropped frame: skip it, but give up if it keeps happening.
                failures += 1
                if failures >= config.MAX_CONSECUTIVE_FRAME_FAILURES:
                    print("Error: webcam stopped delivering frames.")
                    return 1
                if self._quit_requested(cv2.waitKey(1)):
                    return 0
                continue
            failures = 0

            self.process_frame(frame)
            cv2.imshow(config.WINDOW_NAME, frame)
            self._window_shown = True

            if self._quit_requested(cv2.waitKey(1)):
                return 0
            if self.mouse.failsafe_triggered:
                print("PyAutoGUI fail-safe triggered (mouse in screen corner). Exiting.")
                return 0

    def process_frame(self, frame):
        """Detect the hand, run gestures, move the mouse, draw the overlay."""
        landmarks = self.detector.detect(frame)
        if landmarks is not None:
            self.detector.draw_landmarks(frame, landmarks)

        for event in self.recognizer.update(landmarks):
            self.mouse.handle(event)

        color = (
            config.STATUS_COLOR_PAUSED
            if self.recognizer.paused
            else config.STATUS_COLOR_ACTIVE
        )
        cv2.putText(
            frame, self.recognizer.status_text, (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
        )

    def _quit_requested(self, key):
        """True for q / Q, or when the window's close button was clicked."""
        if (key & 0xFF) in config.QUIT_KEYS:
            return True
        if not self._window_shown:
            return False  # no window yet, nothing to have been closed
        try:
            visible = cv2.getWindowProperty(config.WINDOW_NAME, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            return True
        return visible < 1

"""Tests for mouse_controller.py (and safe shutdown of the application).

A FakePyAutoGUI records calls, so the real mouse is NEVER touched.
"""

import unittest
from unittest import mock

import config
from gestures import (
    BeginClick, CancelClick, Click, MoveCursor, ResetMotion, SetPaused,
)
from mouse_controller import MouseController


class FakePyAutoGUI:
    """Stand-in for the pyautogui module."""

    class FailSafeException(Exception):
        pass

    def __init__(self, width=1920, height=1080):
        self.FAILSAFE = None
        self.PAUSE = None
        self._size = (width, height)
        self.calls = []
        self.raise_on = {}          # method name -> exception to raise
        self._pos = (500, 500)

    def _record(self, name, *args, **kwargs):
        if name in self.raise_on:
            raise self.raise_on[name]
        self.calls.append((name, args, kwargs))

    def size(self):
        return self._size

    def position(self):
        return self._pos

    def moveTo(self, x, y):
        self._record("moveTo", x, y)
        self._pos = (x, y)

    def click(self, *a, **k):
        self._record("click", *a, **k)

    def doubleClick(self, *a, **k):
        self._record("doubleClick", *a, **k)

    def rightClick(self, *a, **k):
        self._record("rightClick", *a, **k)

    def scroll(self, amount):
        self._record("scroll", amount)

    def mouseUp(self):
        self._record("mouseUp")

    def names(self):
        return [c[0] for c in self.calls]

    def of(self, name):
        return [c for c in self.calls if c[0] == name]


class MouseTestCase(unittest.TestCase):
    def setUp(self):
        self.pg = FakePyAutoGUI()
        self.mouse = MouseController(backend=self.pg)


class TestSetup(MouseTestCase):
    def test_failsafe_stays_enabled_and_pause_is_zero(self):
        self.assertTrue(self.pg.FAILSAFE)
        self.assertEqual(self.pg.PAUSE, 0)

    def test_screen_size_read_from_backend(self):
        self.assertEqual((self.mouse.screen_width, self.mouse.screen_height), (1920, 1080))


class TestCursorBoundaries(MouseTestCase):
    def test_never_reaches_failsafe_corner(self):
        self.mouse.move_to_normalized(0.0, 0.0)
        x, y = self.pg.of("moveTo")[-1][1]
        self.assertGreater(x, 0)
        self.assertGreater(y, 0)
        self.assertEqual((x, y), (config.CURSOR_EDGE_MARGIN, config.CURSOR_EDGE_MARGIN))

    def test_far_edge_is_clamped_inside_screen(self):
        self.mouse.move_to_normalized(1.0, 1.0)
        x, y = self.pg.of("moveTo")[-1][1]
        self.assertLessEqual(x, 1920 - 1 - config.CURSOR_EDGE_MARGIN)
        self.assertLessEqual(y, 1080 - 1 - config.CURSOR_EDGE_MARGIN)

    def test_out_of_range_input_is_clamped(self):
        self.mouse.move_to_normalized(-5.0, 9.0)
        x, y = self.pg.of("moveTo")[-1][1]
        self.assertTrue(0 < x < 1919 and 0 < y < 1079)

    def test_no_moveto_call_ever_hits_a_corner(self):
        corners = {(0, 0), (1919, 0), (0, 1079), (1919, 1079)}
        for nx, ny in [(0, 0), (1, 0), (0, 1), (1, 1), (-1, -1), (2, 2)]:
            self.mouse.reset_motion()
            self.mouse.move_to_normalized(nx, ny)
        for _, args, _ in self.pg.of("moveTo"):
            self.assertNotIn(args, corners)


class TestSmoothingAndDeadzone(MouseTestCase):
    def test_first_move_snaps_to_target(self):
        self.mouse.move_to_normalized(0.5, 0.5)
        self.assertEqual(self.pg.of("moveTo")[0][1], (960, 540))

    def test_later_moves_are_smoothed(self):
        self.mouse.move_to_normalized(0.5, 0.5)
        self.mouse.move_to_normalized(0.6, 0.5)     # target x = 1152
        x, _ = self.pg.of("moveTo")[-1][1]
        expected = 960 + (1152 - 960) * config.CURSOR_SMOOTHING
        self.assertAlmostEqual(x, expected, delta=1)

    def test_float_state_lets_slow_movement_accumulate(self):
        self.mouse.move_to_normalized(0.5, 0.5)
        n_before = len(self.pg.of("moveTo"))
        # Tiny steady shift: each step is < deadzone, but float state keeps
        # accumulating, so the cursor must eventually follow.
        target = 0.5 + 12 / 1920
        for _ in range(60):
            self.mouse.move_to_normalized(target, 0.5)
        self.assertGreater(len(self.pg.of("moveTo")), n_before)
        self.assertAlmostEqual(self.pg.of("moveTo")[-1][1][0], 972, delta=config.CURSOR_DEADZONE_PIXELS + 1)

    def test_deadzone_ignores_jitter(self):
        self.mouse.move_to_normalized(0.5, 0.5)
        n = len(self.pg.of("moveTo"))
        for dx in (1, -1, 1, -1, 0):
            self.mouse.move_to_normalized(0.5 + dx / 1920, 0.5)
        self.assertEqual(len(self.pg.of("moveTo")), n)

    def test_reset_motion_snaps_again(self):
        self.mouse.move_to_normalized(0.2, 0.2)
        self.mouse.reset_motion()
        self.mouse.move_to_normalized(0.8, 0.8)
        self.assertEqual(self.pg.of("moveTo")[-1][1], (round(0.8 * 1920), round(0.8 * 1080)))


class TestClicks(MouseTestCase):
    def test_delayed_click_uses_original_pinch_position(self):
        self.mouse.move_to_normalized(0.25, 0.25)
        anchor = self.pg.of("moveTo")[-1][1]
        self.mouse.handle(BeginClick())
        # Cursor ends up somewhere else before the delayed click fires.
        self.mouse.reset_motion()
        self.mouse.move_to_normalized(0.9, 0.9)
        self.mouse.handle(Click())
        self.assertEqual(self.pg.of("click")[0][1], anchor)

    def test_anchor_is_used_only_once(self):
        self.mouse.move_to_normalized(0.25, 0.25)
        self.mouse.handle(BeginClick())
        self.mouse.handle(Click())
        self.mouse.handle(Click())
        self.assertEqual(self.pg.of("click")[1][1], ())   # plain click, no stale anchor

    def test_second_pinch_keeps_first_anchor_for_double_click(self):
        self.mouse.move_to_normalized(0.25, 0.25)
        anchor = self.pg.of("moveTo")[-1][1]
        self.mouse.begin_click()
        self.mouse.reset_motion()
        self.mouse.move_to_normalized(0.9, 0.9)
        self.mouse.begin_click()            # second pinch must not move the anchor
        self.mouse.double_click()
        call = self.pg.of("doubleClick")[0]
        self.assertEqual(call[1], anchor)
        self.assertEqual(call[2]["interval"], config.DOUBLE_CLICK_INTERVAL)

    def test_cancel_click_forgets_anchor(self):
        self.mouse.move_to_normalized(0.25, 0.25)
        self.mouse.handle(BeginClick())
        self.mouse.handle(CancelClick())
        self.mouse.handle(Click())
        self.assertEqual(self.pg.of("click")[0][1], ())

    def test_right_click_and_scroll(self):
        self.mouse.right_click()
        self.mouse.scroll(30)
        self.mouse.scroll(-30)
        self.assertEqual(self.pg.names(), ["rightClick", "scroll", "scroll"])
        self.assertEqual([c[1] for c in self.pg.of("scroll")], [(30,), (-30,)])

    def test_pause_event_releases_button_and_clears_state(self):
        self.mouse.move_to_normalized(0.25, 0.25)
        self.mouse.handle(BeginClick())
        self.mouse.handle(SetPaused(True))
        self.assertIn("mouseUp", self.pg.names())
        self.mouse.handle(Click())
        self.assertEqual(self.pg.of("click")[0][1], ())

    def test_resume_event_does_not_release_button(self):
        self.mouse.handle(SetPaused(False))
        self.assertNotIn("mouseUp", self.pg.names())

    def test_events_dispatch_move_and_reset(self):
        self.mouse.handle(MoveCursor(0.5, 0.5))
        self.mouse.handle(ResetMotion())
        self.assertEqual(len(self.pg.of("moveTo")), 1)


class TestFailSafe(MouseTestCase):
    def test_failsafe_is_handled_gracefully(self):
        self.pg.raise_on["moveTo"] = FakePyAutoGUI.FailSafeException("corner")
        self.mouse.move_to_normalized(0.5, 0.5)          # must not raise
        self.assertTrue(self.mouse.failsafe_triggered)

    def test_no_more_mouse_calls_after_failsafe(self):
        self.pg.raise_on["click"] = FakePyAutoGUI.FailSafeException()
        self.mouse.click()
        self.pg.raise_on.clear()
        self.mouse.right_click()
        self.mouse.scroll(30)
        self.assertEqual(self.pg.calls, [])


class TestSafeShutdown(MouseTestCase):
    def test_shutdown_releases_mouse_button(self):
        self.mouse.shutdown()
        self.assertEqual(self.pg.names(), ["mouseUp"])

    def test_shutdown_never_raises_even_on_failsafe(self):
        self.pg.raise_on["mouseUp"] = FakePyAutoGUI.FailSafeException()
        self.mouse.shutdown()

    def test_shutdown_never_raises_on_other_errors(self):
        self.pg.raise_on["mouseUp"] = RuntimeError("boom")
        self.mouse.shutdown()

    def test_shutdown_twice_is_safe(self):
        self.mouse.shutdown()
        self.mouse.shutdown()


# --------------------------------------------------------------------------
# Application-level shutdown (uses fake camera/detector; no real devices)
# --------------------------------------------------------------------------
try:
    import app as app_module
except ImportError:      # OpenCV not installed: skip these tests
    app_module = None


class FakeCamera:
    def __init__(self, frames, fail_release=False):
        self._frames = list(frames)
        self.released = False
        self.fail_release = fail_release

    def read(self):
        if self._frames:
            return self._frames.pop(0)
        return (False, None)

    def release(self):
        self.released = True
        if self.fail_release:
            raise RuntimeError("release failed")


class FakeDetector:
    def __init__(self, fail_detect=False):
        self.closed = False
        self.fail_detect = fail_detect

    def detect(self, frame):
        if self.fail_detect:
            raise RuntimeError("detector crashed")
        return None

    def draw_landmarks(self, frame, landmarks):
        pass

    def close(self):
        self.closed = True


@unittest.skipIf(app_module is None, "OpenCV not available")
class TestApplicationShutdown(unittest.TestCase):
    def setUp(self):
        self.pg = FakePyAutoGUI()
        self.mouse = MouseController(backend=self.pg)
        cv2 = app_module.cv2
        patches = [
            mock.patch.object(cv2, "imshow"),
            mock.patch.object(cv2, "putText"),
            mock.patch.object(cv2, "destroyAllWindows"),
            mock.patch.object(cv2, "getWindowProperty", return_value=1.0),
        ]
        self.waitkey = mock.patch.object(cv2, "waitKey", return_value=-1)
        for p in patches + [self.waitkey]:
            p.start()
            self.addCleanup(p.stop)

    def make_app(self, camera, detector):
        return app_module.GestureApp(camera=camera, detector=detector, mouse=self.mouse)

    def test_release_resources_runs_every_step(self):
        ran = []

        def bad():
            raise RuntimeError("fail")

        app_module.release_resources(
            [("a", lambda: ran.append("a")), ("b", bad), ("c", lambda: ran.append("c"))]
        )
        self.assertEqual(ran, ["a", "c"])

    def test_quit_with_lowercase_q(self):
        self.waitkey.stop()
        with mock.patch.object(app_module.cv2, "waitKey", return_value=ord("q")):
            cam, det = FakeCamera([(True, object())] * 5), FakeDetector()
            self.assertEqual(self.make_app(cam, det).run(), 0)
        self.waitkey.start()
        self.assertTrue(cam.released and det.closed)

    def test_quit_with_uppercase_q(self):
        self.waitkey.stop()
        with mock.patch.object(app_module.cv2, "waitKey", return_value=ord("Q")):
            cam, det = FakeCamera([(True, object())] * 5), FakeDetector()
            self.assertEqual(self.make_app(cam, det).run(), 0)
        self.waitkey.start()

    def test_window_close_button_exits(self):
        with mock.patch.object(app_module.cv2, "getWindowProperty", return_value=0.0):
            cam, det = FakeCamera([(True, object())] * 5), FakeDetector()
            self.assertEqual(self.make_app(cam, det).run(), 0)
        self.assertTrue(cam.released and det.closed)

    def test_dropped_frames_are_skipped_then_recover(self):
        frames = [(False, None)] * 3 + [(True, object())] * 2
        cam, det = FakeCamera(frames), FakeDetector()
        # Camera runs dry after the real frames -> too many failures -> exit 1.
        self.assertEqual(self.make_app(cam, det).run(), 1)
        self.assertTrue(cam.released and det.closed)

    def test_dead_camera_exits_with_error_and_cleans_up(self):
        cam, det = FakeCamera([]), FakeDetector()
        self.assertEqual(self.make_app(cam, det).run(), 1)
        self.assertTrue(cam.released and det.closed)
        self.assertIn("mouseUp", self.pg.names())

    def test_cleanup_continues_when_camera_release_fails(self):
        cam, det = FakeCamera([], fail_release=True), FakeDetector()
        self.make_app(cam, det).run()
        self.assertTrue(det.closed)
        self.assertIn("mouseUp", self.pg.names())

    def test_cleanup_happens_when_detector_crashes(self):
        cam, det = FakeCamera([(True, object())]), FakeDetector(fail_detect=True)
        with self.assertRaises(RuntimeError):
            self.make_app(cam, det).run()
        self.assertTrue(cam.released and det.closed)
        self.assertIn("mouseUp", self.pg.names())

    def test_failsafe_stops_loop_cleanly(self):
        self.mouse.failsafe_triggered = True
        cam, det = FakeCamera([(True, object())] * 5), FakeDetector()
        self.assertEqual(self.make_app(cam, det).run(), 0)
        self.assertTrue(cam.released and det.closed)


if __name__ == "__main__":
    unittest.main()

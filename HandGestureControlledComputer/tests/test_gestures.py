"""Tests for gestures.py. No camera, MediaPipe or mouse is used.

Time is controlled by FakeClock, and hands are built from fake landmarks.
"""

import unittest
from collections import namedtuple

import config
from gestures import (
    BeginClick, CancelClick, Click, DoubleClick, GestureRecognizer,
    MoveCursor, ResetMotion, RightClick, Scroll, SetPaused,
)

Point = namedtuple("Point", ["x", "y"])
DT = 0.033  # about 30 frames per second


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def advance(self, seconds):
        self.now += seconds

    def __call__(self):
        return self.now


def make_hand(index_up=True, middle_up=False, ring_up=False, pinky_up=False,
              index_d=0.20, middle_d=0.20, x=0.5, y=0.5):
    """Build 21 fake landmarks.

    The index tip is at (x, y). The thumb tip is ``index_d`` to its right and
    the middle tip is ``middle_d`` to the right of the thumb, so both pinch
    distances are exactly what you ask for.
    """
    pts = [Point(0.5, 0.9)] * 21
    thumb_x = x + index_d
    pts[4] = Point(thumb_x, y)
    pts[3] = Point(thumb_x - 0.01, y)
    for tip, pip, up, tip_x in (
        (8, 6, index_up, x),
        (12, 10, middle_up, thumb_x + middle_d),
        (16, 14, ring_up, x + 0.30),
        (20, 18, pinky_up, x + 0.35),
    ):
        pts[tip] = Point(tip_x, y)
        pts[pip] = Point(tip_x, y + 0.05 if up else y - 0.05)
    return pts


def palm(**kw):
    return make_hand(True, True, True, True, **kw)


def pointing(**kw):
    return make_hand(True, False, False, False, **kw)


def two_fingers(**kw):
    return make_hand(True, True, False, False, **kw)


def fist(**kw):
    return make_hand(False, False, False, False, **kw)


class GestureTestCase(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.rec = GestureRecognizer(clock=self.clock)

    def step(self, hand, dt=DT):
        """Advance time, process one frame, return its events."""
        self.clock.advance(dt)
        return self.rec.update(hand)

    def hold(self, hand_factory, seconds, **kw):
        """Feed the same hand for ``seconds``; return all events."""
        events = []
        for _ in range(max(1, round(seconds / DT))):
            events += self.step(hand_factory(**kw))
        return events

    @staticmethod
    def of(events, kind):
        return [e for e in events if isinstance(e, kind)]


# ==========================================================================
class TestPointing(GestureTestCase):
    def test_pointing_moves_cursor(self):
        events = self.step(pointing(x=0.3, y=0.6))
        self.assertEqual(events, [MoveCursor(0.3, 0.6)])

    def test_fist_resets_cursor_smoothing_once(self):
        self.step(pointing())
        self.assertEqual(self.of(self.step(fist()), ResetMotion), [ResetMotion()])
        self.assertEqual(self.of(self.step(fist()), ResetMotion), [])

    def test_two_fingers_do_not_move_cursor(self):
        self.assertEqual(self.of(self.step(two_fingers()), MoveCursor), [])

    def test_cursor_frozen_while_closing_left_pinch(self):
        # Between START (0.045) and the freeze distance the cursor must not move.
        events = self.step(pointing(index_d=0.050))
        self.assertEqual(self.of(events, MoveCursor), [])

    def test_cursor_frozen_while_closing_right_pinch(self):
        events = self.step(pointing(middle_d=0.050))
        self.assertEqual(self.of(events, MoveCursor), [])

    def test_cursor_frozen_during_right_click_pinch(self):
        self.step(pointing(middle_d=0.03))  # right-click fires
        events = self.hold(pointing, 0.3, middle_d=0.03)
        self.assertEqual(self.of(events, MoveCursor), [])

    def test_cursor_frozen_while_single_click_pending(self):
        self.step(pointing(index_d=0.03))
        events = self.step(pointing(index_d=0.20))  # released, click pending
        self.assertEqual(self.of(events, MoveCursor), [])

    def test_cursor_moves_again_after_click_completes(self):
        self.step(pointing(index_d=0.03))
        self.hold(pointing, config.DOUBLE_PINCH_WINDOW + 0.1, index_d=0.20)
        self.assertEqual(len(self.of(self.step(pointing()), MoveCursor)), 1)


# ==========================================================================
class TestSingleClick(GestureTestCase):
    def test_single_click_after_double_pinch_window(self):
        events = self.step(pointing(index_d=0.03))
        self.assertEqual(self.of(events, BeginClick), [BeginClick()])
        events += self.step(pointing(index_d=0.20))
        events += self.hold(pointing, config.DOUBLE_PINCH_WINDOW + 0.1, index_d=0.20)
        self.assertEqual(len(self.of(events, Click)), 1)
        self.assertEqual(self.of(events, DoubleClick), [])

    def test_no_click_before_window_expires(self):
        self.step(pointing(index_d=0.03))
        events = self.hold(pointing, config.DOUBLE_PINCH_WINDOW - 0.1, index_d=0.20)
        self.assertEqual(self.of(events, Click), [])

    def test_pinch_hysteresis_prevents_double_count(self):
        # Distance wobbling between START and RELEASE must stay ONE pinch.
        events = self.step(pointing(index_d=0.03))
        for d in (0.055, 0.04, 0.06, 0.03, 0.05):
            events += self.step(pointing(index_d=d))
        self.assertEqual(len(self.of(events, BeginClick)), 1)
        self.assertEqual(self.of(events, DoubleClick), [])

    def test_expired_click_is_flushed_before_new_pinch(self):
        self.step(pointing(index_d=0.03))
        self.step(pointing(index_d=0.20))
        # Jump straight past the window and pinch again in the same frame.
        events = self.step(pointing(index_d=0.03), dt=config.DOUBLE_PINCH_WINDOW + 0.2)
        self.assertEqual(self.of(events, Click), [Click()])
        # Click must come BEFORE the new BeginClick so the anchors don't mix.
        self.assertLess(events.index(Click()), events.index(BeginClick()))


class TestDoubleClick(GestureTestCase):
    def test_two_quick_pinches_double_click(self):
        events = self.step(pointing(index_d=0.03))
        events += self.step(pointing(index_d=0.20))
        events += self.step(pointing(index_d=0.03))
        events += self.hold(pointing, 1.0, index_d=0.20)
        self.assertEqual(self.of(events, DoubleClick), [DoubleClick()])
        self.assertEqual(self.of(events, Click), [])

    def test_slow_second_pinch_is_two_single_clicks(self):
        events = self.step(pointing(index_d=0.03))
        events += self.hold(pointing, 0.6, index_d=0.20)
        events += self.step(pointing(index_d=0.03))
        events += self.hold(pointing, 0.6, index_d=0.20)
        self.assertEqual(len(self.of(events, Click)), 2)
        self.assertEqual(self.of(events, DoubleClick), [])

    def test_held_pinch_is_not_a_double_click(self):
        events = self.hold(pointing, 1.0, index_d=0.03)
        self.assertEqual(self.of(events, DoubleClick), [])


# ==========================================================================
class TestRightClick(GestureTestCase):
    def test_thumb_middle_pinch_right_clicks_once(self):
        events = self.step(pointing(middle_d=0.03))
        events += self.hold(pointing, 1.0, middle_d=0.03)  # keep holding
        self.assertEqual(self.of(events, RightClick), [RightClick()])

    def test_right_click_cooldown(self):
        events = self.step(pointing(middle_d=0.03))
        events += self.step(pointing(middle_d=0.20))   # release
        events += self.step(pointing(middle_d=0.03))   # too soon
        self.assertEqual(len(self.of(events, RightClick)), 1)
        self.clock.advance(config.RIGHT_CLICK_COOLDOWN)
        events = self.step(pointing(middle_d=0.20))
        events += self.step(pointing(middle_d=0.03))
        self.assertEqual(len(self.of(events, RightClick)), 1)


# ==========================================================================
class TestSimultaneousPinch(GestureTestCase):
    def test_both_pinching_closer_index_wins(self):
        events = self.step(pointing(index_d=0.02, middle_d=0.04))
        self.assertEqual(self.of(events, BeginClick), [BeginClick()])
        self.assertEqual(self.of(events, RightClick), [])

    def test_both_pinching_closer_middle_wins(self):
        events = self.step(pointing(index_d=0.04, middle_d=0.02))
        self.assertEqual(self.of(events, RightClick), [RightClick()])
        self.assertEqual(self.of(events, BeginClick), [])

    def test_left_held_blocks_right_click(self):
        self.step(pointing(index_d=0.03))
        events = self.step(pointing(index_d=0.03, middle_d=0.03))
        self.assertEqual(self.of(events, RightClick), [])

    def test_right_held_blocks_left_click(self):
        self.step(pointing(middle_d=0.03))
        events = self.step(pointing(index_d=0.03, middle_d=0.03))
        self.assertEqual(self.of(events, BeginClick), [])
        self.assertEqual(self.of(events, Click), [])


# ==========================================================================
class TestScroll(GestureTestCase):
    def enter_scroll_mode(self, y=0.5):
        self.hold(two_fingers, config.SCROLL_ENTER_DELAY + 0.1, y=y)

    def test_slow_movement_accumulates_into_scroll_up(self):
        self.enter_scroll_mode()
        events, y = [], 0.5
        for _ in range(20):          # 0.005 per frame is far below the threshold
            y -= 0.005
            events += self.step(two_fingers(y=y))
        scrolls = self.of(events, Scroll)
        self.assertTrue(scrolls)
        self.assertTrue(all(s.amount == config.SCROLL_AMOUNT for s in scrolls))

    def test_downward_movement_scrolls_down(self):
        self.enter_scroll_mode()
        events, y = [], 0.5
        for _ in range(20):
            y += 0.005
            events += self.step(two_fingers(y=y))
        scrolls = self.of(events, Scroll)
        self.assertTrue(scrolls)
        self.assertTrue(all(s.amount == -config.SCROLL_AMOUNT for s in scrolls))

    def test_still_hand_does_not_scroll(self):
        events = self.hold(two_fingers, 1.0)
        self.assertEqual(self.of(events, Scroll), [])

    def test_no_scroll_while_entering_scroll_mode(self):
        # Large movement during the entry delay must be ignored.
        events = self.step(two_fingers(y=0.5))
        events += self.step(two_fingers(y=0.3), dt=0.02)
        events += self.step(two_fingers(y=0.1), dt=0.02)
        self.assertEqual(self.of(events, Scroll), [])

    def test_no_scroll_when_leaving_scroll_mode(self):
        self.enter_scroll_mode()
        events = self.step(pointing(y=0.1))   # fingers change AND hand jumps
        events += self.step(two_fingers(y=0.1))  # re-enter at new place
        self.assertEqual(self.of(events, Scroll), [])

    def test_scroll_cooldown(self):
        self.enter_scroll_mode()
        events = self.step(two_fingers(y=0.40))   # big jump -> one scroll
        events += self.step(two_fingers(y=0.30), dt=0.01)  # inside cooldown
        self.assertEqual(len(self.of(events, Scroll)), 1)


# ==========================================================================
class TestPauseResume(GestureTestCase):
    def test_palm_held_one_second_pauses(self):
        events = self.hold(palm, config.PAUSE_HOLD_SECONDS + 0.1)
        self.assertEqual(self.of(events, SetPaused), [SetPaused(True)])
        self.assertTrue(self.rec.paused)

    def test_palm_held_less_than_one_second_does_nothing(self):
        events = self.hold(palm, config.PAUSE_HOLD_SECONDS - 0.2)
        self.assertEqual(self.of(events, SetPaused), [])
        self.assertFalse(self.rec.paused)

    def test_paused_ignores_all_gestures(self):
        self.hold(palm, 1.1)
        self.step(fist())  # release palm
        for hand in (pointing(), pointing(index_d=0.03), pointing(middle_d=0.03),
                     two_fingers(y=0.2)):
            self.assertEqual(self.step(hand), [])
        self.assertEqual(self.hold(pointing, 1.0, index_d=0.03), [])

    def test_resume_after_second_hold(self):
        self.hold(palm, 1.1)
        self.step(fist())
        self.clock.advance(config.PAUSE_COOLDOWN)
        events = self.hold(palm, 1.1)
        self.assertEqual(self.of(events, SetPaused), [SetPaused(False)])
        self.assertFalse(self.rec.paused)


class TestOpenPalmReleaseRequirement(GestureTestCase):
    def test_holding_palm_toggles_only_once(self):
        events = self.hold(palm, 10.0)
        self.assertEqual(len(self.of(events, SetPaused)), 1)

    def test_must_release_palm_before_next_toggle(self):
        self.hold(palm, 1.1)                  # pause
        self.clock.advance(config.PAUSE_COOLDOWN + 1)
        events = self.hold(palm, 3.0)         # still the SAME palm: no toggle
        self.assertEqual(self.of(events, SetPaused), [])
        self.step(fist())                      # release
        events = self.hold(palm, 1.1)          # new palm hold
        self.assertEqual(self.of(events, SetPaused), [SetPaused(False)])

    def test_hold_timer_restarts_after_release(self):
        self.hold(palm, 0.8)
        self.step(fist())
        events = self.hold(palm, 0.8)
        self.assertEqual(self.of(events, SetPaused), [])


# ==========================================================================
class TestHandDisappearance(GestureTestCase):
    def test_hand_lost_cancels_pending_click(self):
        self.step(pointing(index_d=0.03))
        self.step(pointing(index_d=0.20))   # click now pending
        events = self.step(None)
        self.assertEqual(self.of(events, CancelClick), [CancelClick()])
        events = self.hold(lambda: None, 1.0)
        self.assertEqual(self.of(events, Click), [])

    def test_hand_lost_while_pinching_cancels_click(self):
        self.step(pointing(index_d=0.03))
        events = self.step(None)
        events += self.hold(lambda: None, 1.0)
        self.assertEqual(self.of(events, Click), [])

    def test_hand_lost_resets_pinch_state(self):
        self.step(pointing(index_d=0.03))
        self.step(None)
        events = self.step(pointing(index_d=0.03))   # a fresh pinch is possible
        self.assertEqual(self.of(events, BeginClick), [BeginClick()])

    def test_hand_lost_resets_cursor_smoothing(self):
        self.step(pointing())
        self.assertEqual(self.of(self.step(None), ResetMotion), [ResetMotion()])

    def test_hand_lost_keeps_pause_state(self):
        self.hold(palm, 1.1)
        self.step(None)
        self.assertTrue(self.rec.paused)
        self.assertIn("show hand", self.rec.status_text)

    def test_hand_lost_resets_palm_latch(self):
        self.hold(palm, 1.1)       # paused, latched
        self.step(None)            # hand leaves
        self.clock.advance(config.PAUSE_COOLDOWN)
        events = self.hold(palm, 1.1)
        self.assertEqual(self.of(events, SetPaused), [SetPaused(False)])


class TestPendingClickCancellation(GestureTestCase):
    def test_pause_cancels_pending_click(self):
        # Open palm is held; a pinch starts (click pending); then the 1 s
        # hold completes and pause triggers.
        events = self.hold(palm, 0.8)
        events += self.step(palm(index_d=0.03))
        self.assertIn(BeginClick(), events)
        events = self.step(palm(index_d=0.20), dt=0.3)
        self.assertIn(CancelClick(), events)
        self.assertIn(SetPaused(True), events)
        later = self.hold(lambda: palm(index_d=0.20), 1.5)
        self.assertEqual(self.of(later, Click), [])
        self.assertEqual(self.of(later, DoubleClick), [])


if __name__ == "__main__":
    unittest.main()

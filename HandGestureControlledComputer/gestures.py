"""Gesture recognition.

``GestureRecognizer.update()`` looks at one frame of hand landmarks and
returns a list of *events* (move the cursor, click, scroll, pause ...).
It never touches the mouse itself - ``mouse_controller.py`` does that -
which makes every gesture easy to unit-test.
"""

import time
from dataclasses import dataclass

import config
from hand_detector import get_finger_states, pinch_distance


# --------------------------------------------------------------------------
# Events produced by the recognizer
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class MoveCursor:
    """Move the cursor to a normalised (0..1) image position."""
    x: float
    y: float


@dataclass(frozen=True)
class BeginClick:
    """A left pinch started: remember where the cursor is right now."""


@dataclass(frozen=True)
class Click:
    """Single left-click at the position remembered by BeginClick."""


@dataclass(frozen=True)
class DoubleClick:
    """Double left-click at the position remembered by BeginClick."""


@dataclass(frozen=True)
class RightClick:
    """Right-click at the current cursor position."""


@dataclass(frozen=True)
class Scroll:
    """Scroll by ``amount`` (positive = up)."""
    amount: int


@dataclass(frozen=True)
class CancelClick:
    """Forget the remembered click position (pending click was cancelled)."""


@dataclass(frozen=True)
class ResetMotion:
    """Forget cursor-smoothing state."""


@dataclass(frozen=True)
class SetPaused:
    """Pause / resume changed."""
    paused: bool


# --------------------------------------------------------------------------
# Recognizer
# --------------------------------------------------------------------------
class GestureRecognizer:
    def __init__(self, clock=time.monotonic):
        self._clock = clock  # Bug 13: monotonic clock, injectable for tests

        # Pause / resume
        self.paused = False
        self.hand_visible = False
        self._palm_start = None
        self._palm_latched = False   # True until the palm is released (Bug 2)
        self._last_toggle = None

        # Left pinch / click
        self.left_pinching = False
        self.pending_click = False
        self._last_left_pinch = None

        # Right pinch
        self.right_pinching = False
        self._last_right_click = None

        # Cursor
        self._cursor_tracking = False

        # Scroll
        self._scroll_enter = None
        self._scroll_prev_y = None
        self._scroll_accum = 0.0
        self._last_scroll = None

    # ------------------------------------------------------------------
    @property
    def status_text(self):
        if self.paused:
            return (
                "PAUSED - hold open palm to resume"
                if self.hand_visible
                else "PAUSED - show hand"
            )
        return (
            "ACTIVE - open palm to pause"
            if self.hand_visible
            else "ACTIVE - show hand"
        )

    # ------------------------------------------------------------------
    def update(self, hand_landmarks, now=None):
        """Process one frame. ``hand_landmarks`` is None when no hand."""
        if now is None:
            now = self._clock()
        events = []

        if hand_landmarks is None:
            # Hand lost: clear everything and cancel any pending click (Bug 4).
            self.hand_visible = False
            self._palm_start = None
            self._palm_latched = False
            self._reset_motion_and_clicks(events)
            return events

        self.hand_visible = True
        fingers = get_finger_states(hand_landmarks)
        self._update_pause(fingers, now, events)

        if not self.paused:
            self._update_pinches_and_cursor(hand_landmarks, fingers, now, events)
            self._update_scroll(hand_landmarks, fingers, now, events)
        return events

    # ------------------------------------------------------------------
    def _reset_motion_and_clicks(self, events):
        """Reset all gesture state except pause status and pause timers."""
        if (
            self.left_pinching or self.right_pinching
            or self.pending_click or self._last_left_pinch is not None
        ):
            events.append(CancelClick())
        if self._cursor_tracking:
            events.append(ResetMotion())
        self.left_pinching = False
        self.right_pinching = False
        self.pending_click = False
        self._last_left_pinch = None
        self._cursor_tracking = False
        self._reset_scroll()

    def _reset_scroll(self):
        self._scroll_enter = None
        self._scroll_prev_y = None
        self._scroll_accum = 0.0

    # ------------------------------------------------------------------
    def _update_pause(self, fingers, now, events):
        """Open palm held for 1 second toggles pause; release needed to retoggle."""
        open_palm = (
            fingers.index_up and fingers.middle_up
            and fingers.ring_up and fingers.pinky_up
        )
        if not open_palm:
            self._palm_start = None
            self._palm_latched = False
            return

        if self._palm_start is None:
            self._palm_start = now
        cooldown_ok = (
            self._last_toggle is None
            or now - self._last_toggle >= config.PAUSE_COOLDOWN
        )
        if (
            not self._palm_latched
            and now - self._palm_start >= config.PAUSE_HOLD_SECONDS
            and cooldown_ok
        ):
            self.paused = not self.paused
            self._last_toggle = now
            self._palm_latched = True  # must release palm before next toggle
            self._reset_motion_and_clicks(events)
            events.append(SetPaused(self.paused))

    # ------------------------------------------------------------------
    def _update_pinches_and_cursor(self, hand, fingers, now, events):
        index_d = pinch_distance(hand, 8)
        middle_d = pinch_distance(hand, 12)

        # Release (hysteresis)
        if index_d > config.PINCH_RELEASE_DISTANCE:
            self.left_pinching = False
        if middle_d > config.PINCH_RELEASE_DISTANCE:
            self.right_pinching = False

        # Which pinch may start? (Bug 5) Only one at a time, and never while
        # the other one is still held.
        left_start = (
            index_d < config.PINCH_START_DISTANCE
            and not self.left_pinching
            and not self.right_pinching
        )
        right_cooldown_ok = (
            self._last_right_click is None
            or now - self._last_right_click >= config.RIGHT_CLICK_COOLDOWN
        )
        right_start = (
            middle_d < config.PINCH_START_DISTANCE
            and not self.right_pinching
            and not self.left_pinching
            and right_cooldown_ok
        )
        if left_start and right_start:
            # Both fingers touching the thumb: the closer one wins.
            if index_d <= middle_d:
                right_start = False
            else:
                left_start = False

        if left_start:
            self._start_left_pinch(now, events)

        # No second pinch arrived in time: perform the single click.
        if (
            self.pending_click
            and self._last_left_pinch is not None
            and now - self._last_left_pinch > config.DOUBLE_PINCH_WINDOW
        ):
            events.append(Click())
            self.pending_click = False
            self._last_left_pinch = None

        if right_start:
            events.append(RightClick())
            self._last_right_click = now
            self.right_pinching = True

        # Cursor: only while pointing and not about to / currently clicking.
        frozen = (
            self.left_pinching
            or self.right_pinching
            or self.pending_click
            or index_d < config.CLICK_FREEZE_DISTANCE
            or middle_d < config.CLICK_FREEZE_DISTANCE
        )
        pointing = (
            fingers.index_up and not fingers.middle_up
            and not fingers.ring_up and not fingers.pinky_up
        )
        if pointing and not frozen:
            tip = hand[8]
            events.append(MoveCursor(tip.x, tip.y))
            self._cursor_tracking = True
        elif not fingers.index_up and self._cursor_tracking:
            events.append(ResetMotion())
            self._cursor_tracking = False

    def _start_left_pinch(self, now, events):
        if (
            self.pending_click
            and self._last_left_pinch is not None
            and now - self._last_left_pinch <= config.DOUBLE_PINCH_WINDOW
        ):
            # Second separate pinch in time: double-click.
            events.append(DoubleClick())
            self.pending_click = False
            self._last_left_pinch = None
        else:
            if self.pending_click:
                # Earlier click timed out: finish it first.
                events.append(Click())
            # First pinch: remember the cursor position, wait for a 2nd pinch.
            events.append(BeginClick())
            self.pending_click = True
            self._last_left_pinch = now
        self.left_pinching = True

    # ------------------------------------------------------------------
    def _update_scroll(self, hand, fingers, now, events):
        """Two fingers up. Hand movement is accumulated (Bug 8)."""
        scroll_mode = (
            fingers.index_up and fingers.middle_up
            and not fingers.ring_up and not fingers.pinky_up
        )
        if not scroll_mode:
            self._reset_scroll()
            return

        current_y = (hand[8].y + hand[12].y) / 2
        if self._scroll_enter is None:
            # Just entered scroll mode: start measuring from here.
            self._scroll_enter = now
            self._scroll_accum = 0.0
        elif now - self._scroll_enter >= config.SCROLL_ENTER_DELAY:
            self._scroll_accum += self._scroll_prev_y - current_y  # up = positive
            cooldown_ok = (
                self._last_scroll is None
                or now - self._last_scroll >= config.SCROLL_COOLDOWN
            )
            if abs(self._scroll_accum) >= config.SCROLL_THRESHOLD and cooldown_ok:
                direction = 1 if self._scroll_accum > 0 else -1
                events.append(Scroll(direction * config.SCROLL_AMOUNT))
                self._last_scroll = now
                self._scroll_accum = 0.0
        self._scroll_prev_y = current_y

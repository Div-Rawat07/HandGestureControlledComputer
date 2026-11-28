"""Mouse control (cursor, clicks, scrolling) and mouse safety.

All PyAutoGUI calls live here. A ``backend`` object can be injected so the
unit tests never touch the real mouse.
"""

import math

import config
from gestures import (
    BeginClick, CancelClick, Click, DoubleClick, MoveCursor,
    ResetMotion, RightClick, Scroll, SetPaused,
)


class MouseController:
    def __init__(self, backend=None, screen_size=None):
        if backend is None:
            import pyautogui as backend  # imported here so tests need no display
        self._pg = backend

        # Keep the fail-safe ON; remove PyAutoGUI's built-in 0.1 s sleep (Bug 9).
        self._pg.FAILSAFE = True
        self._pg.PAUSE = config.PYAUTOGUI_PAUSE

        self.screen_width, self.screen_height = screen_size or self._pg.size()

        self.failsafe_triggered = False
        self._smooth_x = None        # float smoothing state (Bug 7)
        self._smooth_y = None
        self.position = None         # last (int x, int y) we moved to
        self._click_anchor = None    # where the current click sequence began

    # ------------------------------------------------------------------
    # Safety wrapper
    # ------------------------------------------------------------------
    def _call(self, func, *args, **kwargs):
        """Run a PyAutoGUI call; turn the fail-safe into a clean stop flag."""
        if self.failsafe_triggered:
            return False
        try:
            func(*args, **kwargs)
            return True
        except self._pg.FailSafeException:
            self.failsafe_triggered = True
            return False

    # ------------------------------------------------------------------
    # Cursor
    # ------------------------------------------------------------------
    def clamp(self, x, y):
        """Clamp to the screen, staying CURSOR_EDGE_MARGIN px from every edge."""
        m = config.CURSOR_EDGE_MARGIN
        x = max(m, min(self.screen_width - 1 - m, x))
        y = max(m, min(self.screen_height - 1 - m, y))
        return x, y

    def move_to_normalized(self, nx, ny):
        """Move toward a 0..1 image position using smoothing + deadzone."""
        target_x, target_y = self.clamp(nx * self.screen_width, ny * self.screen_height)

        if self._smooth_x is None:
            self._smooth_x, self._smooth_y = float(target_x), float(target_y)
        else:
            # Floats are kept (not truncated) so slow movement still accumulates.
            self._smooth_x += (target_x - self._smooth_x) * config.CURSOR_SMOOTHING
            self._smooth_y += (target_y - self._smooth_y) * config.CURSOR_SMOOTHING

        new_x, new_y = self.clamp(round(self._smooth_x), round(self._smooth_y))
        if self.position is not None:
            if math.hypot(new_x - self.position[0], new_y - self.position[1]) < config.CURSOR_DEADZONE_PIXELS:
                return  # too small: avoid shaking / needless calls
        if self._call(self._pg.moveTo, new_x, new_y):
            self.position = (new_x, new_y)

    def reset_motion(self):
        self._smooth_x = None
        self._smooth_y = None

    # ------------------------------------------------------------------
    # Clicks
    # ------------------------------------------------------------------
    def begin_click(self):
        """Remember the cursor position when the first pinch starts (Bug 3)."""
        if self._click_anchor is None:
            self._click_anchor = self.position or self._current_position()

    def cancel_click(self):
        self._click_anchor = None

    def _current_position(self):
        try:
            p = self._pg.position()
            return (p[0], p[1])
        except self._pg.FailSafeException:
            self.failsafe_triggered = True
            return None

    def _take_anchor(self):
        anchor = self._click_anchor
        self._click_anchor = None
        return anchor

    def click(self):
        anchor = self._take_anchor()
        if anchor is not None:
            self._call(self._pg.click, anchor[0], anchor[1])
        else:
            self._call(self._pg.click)

    def double_click(self):
        anchor = self._take_anchor()
        if anchor is not None:
            self._call(self._pg.doubleClick, anchor[0], anchor[1],
                       interval=config.DOUBLE_CLICK_INTERVAL)
        else:
            self._call(self._pg.doubleClick, interval=config.DOUBLE_CLICK_INTERVAL)

    def right_click(self):
        self._call(self._pg.rightClick)

    def scroll(self, amount):
        self._call(self._pg.scroll, amount)

    def mouse_up(self):
        self._call(self._pg.mouseUp)

    # ------------------------------------------------------------------
    # Event dispatch
    # ------------------------------------------------------------------
    def handle(self, event):
        """Carry out one event produced by GestureRecognizer."""
        if isinstance(event, MoveCursor):
            self.move_to_normalized(event.x, event.y)
        elif isinstance(event, BeginClick):
            self.begin_click()
        elif isinstance(event, Click):
            self.click()
        elif isinstance(event, DoubleClick):
            self.double_click()
        elif isinstance(event, RightClick):
            self.right_click()
        elif isinstance(event, Scroll):
            self.scroll(event.amount)
        elif isinstance(event, CancelClick):
            self.cancel_click()
        elif isinstance(event, ResetMotion):
            self.reset_motion()
        elif isinstance(event, SetPaused):
            self.cancel_click()
            self.reset_motion()
            if event.paused:
                self.mouse_up()

    # ------------------------------------------------------------------
    def shutdown(self):
        """Release the mouse button. Never raises."""
        self._click_anchor = None
        self.reset_motion()
        try:
            self._pg.mouseUp()
        except Exception as exc:  # includes FailSafeException
            print(f"Warning: could not release mouse button: {exc}")

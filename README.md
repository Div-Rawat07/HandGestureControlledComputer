# Hand Gesture Controlled Computer

Control your mouse with hand gestures captured by a webcam. Built with Python, OpenCV, MediaPipe and PyAutoGUI.

## Objectives
- Provide touch-free mouse control (move, click, double-click, right-click, scroll).
- Keep the code modular, testable and beginner-friendly.
- Behave safely: no stuck buttons, no unexpected clicks, clean shutdown.

## Features
- Real-time hand tracking (MediaPipe Hand Landmarker)
- Smoothed cursor movement with a small deadzone
- Left click, double-click, right-click by pinching
- Two-finger scrolling with accumulated movement
- Pause / resume with an open palm
- Pinch hysteresis, click cooldowns, cursor frozen during clicks
- PyAutoGUI fail-safe kept enabled; cursor kept away from screen corners
- 75 automated tests (no webcam or real mouse needed)

## Technologies
Python 3.12 · MediaPipe 0.10.21 · OpenCV 4.11 · PyAutoGUI 0.9.54 · NumPy 1.26 · `unittest`

## Project structure
```text
HandGestureControlledComputer/
├── main.py              # entry point
├── app.py               # webcam, main loop, window, cleanup
├── config.py            # all thresholds and settings
├── hand_detector.py     # MediaPipe + finger helpers
├── gestures.py          # gesture recognition -> events
├── mouse_controller.py  # PyAutoGUI actions + safety
├── hand_landmarker.task # MediaPipe model
├── tests/
│   ├── test_gestures.py
│   └── test_mouse_controller.py
├── requirements.txt
├── README.md
└── .gitignore
```
Data flow: `webcam frame -> HandDetector -> GestureRecognizer -> events -> MouseController`.

## Installation
```powershell
python -m venv venv312
.\venv312\Scripts\Activate.ps1
pip install -r requirements.txt
```
Use Python 3.12. If you already have a working environment, you do not need to reinstall.

## Run
```powershell
python main.py
```
Press `q` / `Q` or close the window to quit.

## Gesture controls
| Action | Gesture |
|---|---|
| Move cursor | Index finger up, other fingers down (point) |
| Left click | Pinch thumb + index finger |
| Double-click | Two quick thumb + index pinches (within 0.4 s) |
| Right click | Pinch thumb + middle finger |
| Scroll | Raise index + middle fingers, move hand up / down |
| Pause / resume | Hold an open palm for 1 s (release before toggling again) |
| Quit | `q` / `Q` key or close the window |

Notes: a single click happens ~0.4 s after the pinch (it waits for a possible second pinch). The cursor is frozen while you pinch.

## Testing
```powershell
python -m unittest discover -s tests -v
```
Tests use a fake clock and a fake PyAutoGUI, so your real mouse is never touched.

## Known limitations
- Webcam behaviour must be tuned by hand; automated tests cannot judge real tracking quality.
- Image is not mirrored (as in the original design), so left/right feels reversed for some users.
- Pinch thresholds are absolute, not hand-size-normalised: they depend on distance to the camera.
- Cursor uses the whole camera frame (no active-region margins), so screen edges are hard to reach.
- Double-click blocks for ~0.12 s (PyAutoGUI interval).
- Single hand only; Windows is the tested platform.

## Future improvements
- MediaPipe VIDEO mode for smoother tracking
- Hand-size-normalised pinch detection
- Mirrored preview and an adjustable active cursor region
- Drag and drop, volume / window gestures
- Settings file or on-screen tuning controls

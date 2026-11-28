"""Entry point: run with ``python main.py``."""

import sys

from app import CameraError, GestureApp


def main():
    try:
        return GestureApp().run()
    except CameraError as exc:
        print(f"Error: {exc}")
        return 1
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    except Exception as exc:
        print(f"Unexpected error: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

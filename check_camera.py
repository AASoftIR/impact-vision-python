from __future__ import annotations

import glob
import os
import sys

import cv2


def main() -> None:
    print("Impact Vision Dojo camera diagnostic")
    print("-" * 42)
    print(f"Python executable: {sys.executable}")
    print(f"Python version:    {sys.version.split()[0]}")
    print(f"OpenCV version:    {cv2.__version__}")
    print(f"Platform:          {sys.platform}")

    if sys.platform.startswith("linux"):
        devices = sorted(glob.glob("/dev/video*"))
        print("\n/dev/video devices:")
        if devices:
            for dev in devices:
                try:
                    stat = os.stat(dev)
                    print(f"  {dev}  mode={oct(stat.st_mode & 0o777)} group={stat.st_gid}")
                except OSError as exc:
                    print(f"  {dev}  {exc}")
        else:
            print("  none found")

    print("\nOpenCV probe:")
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    found = False
    for index in range(10):
        cap = cv2.VideoCapture(index, backend)
        opened = cap.isOpened()
        grabbed = False
        shape = None
        if opened:
            grabbed, frame = cap.read()
            if grabbed and frame is not None:
                shape = frame.shape
        cap.release()
        print(f"  index {index}: opened={opened} frame={grabbed} shape={shape}")
        found = found or (opened and grabbed)

    print("\nResult:")
    if found:
        print("  At least one camera works. Run app.py with that --camera index.")
    else:
        print("  No usable camera reached Python/OpenCV.")
        print("  On real Linux, check /dev/video*, camera privacy switch, and video group permission.")
        print("  On WSL/VM/Docker, expose the webcam to Linux or run the project on the host OS.")


if __name__ == "__main__":
    main()

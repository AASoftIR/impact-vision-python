# Impact Vision XR

A real-time Python webcam/IP-camera project for **face tracking, hand tracking, finger counting, hit detection, gesture effects, sword overlay, finger-snap effects, blink counting, and lightweight face analysis**.

This is designed for weak/old laptops too: it includes a threaded camera reader, low-resolution processing, fast mode, light drawing mode, and frame-skipped face mesh.

> License note: this repository is **source-available**, not open source. See [`LICENSE`](./LICENSE).

---

## Features

### Hand + movement

- One or two-hand tracking
- 21 hand landmarks per hand
- Finger counting: `0-5`
- Static gesture hints:
  - fist
  - open palm
  - point
  - peace
  - OK
  - I-love-you
  - sword grip
- Virtual screen hit/punch detection
- Finger snap detection: thumb + middle pinch, then fast release
- Wave detection
- Sword overlay when the hand looks like a grip/fist/point
- Spark/impact particle effects

### Face

- Face counter
- Person counter proxy using detected faces
- Blink counter using Face Mesh eye geometry
- Mouth open score
- Smile score
- Head tilt estimate
- Teeth visibility hint

The teeth feature is **not a dental counter**. A normal webcam cannot reliably count teeth without a dedicated segmentation/dental model. This project gives only a visual hint like `bright teeth visible`.

### Sign language

This project includes a tiny **gesture dictionary**, not a real sign-language translator. It can label simple hand shapes like `OK`, `PEACE`, `POINT`, and `I-LOVE-YOU`. Real sign-language translation needs a trained dataset/model and support for motion, grammar, handedness, and context.

---

## Why this approach

Impact Vision XR uses MediaPipe because its hand landmarker can detect hand landmarks from images, video frames, or live video and returns handedness plus landmark coordinates. MediaPipe Face Mesh estimates hundreds of face landmarks in real time, which makes blink and mouth geometry possible.

The app uses OpenCV for camera capture, drawing, and display.

---

## Requirements

Recommended:

- Python `3.10`, `3.11`, or `3.12`
- Linux, Windows, or macOS
- Webcam, USB camera, or phone IP camera

Avoid Python `3.14` for now. MediaPipe legacy `mp.solutions` may be missing or unstable there.

---

## Install

```bash
cd impact_vision_xr
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
cd impact_vision_xr
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

---

## Run with a normal webcam

```bash
python app.py
```

Try another camera index:

```bash
python app.py --camera 1
```

List local camera devices:

```bash
python app.py --list-cameras
```

---

## Run with Android IP Webcam

Keep your phone and laptop on the same Wi-Fi. Start your IP webcam app and copy the stream URL.

Common URLs:

```text
http://PHONE_IP:8080/video
http://PHONE_IP:8080/videofeed
```

Run:

```bash
python app.py --source "http://PHONE_IP:8080/video"
```

Example:

```bash
python app.py --source "http://192.168.1.34:8080/video"
```

Test the URL in your browser first. If the browser cannot show the camera, OpenCV will not open it either.

---

## Old laptop / low FPS mode

Use fast mode first:

```bash
python app.py --source "http://PHONE_IP:8080/video" --fast
```

Even faster:

```bash
python app.py --source "http://PHONE_IP:8080/video" --fast --no-face-mesh --max-hands 1
```

Very light hand-only mode:

```bash
python app.py --source "http://PHONE_IP:8080/video" --no-face --no-face-mesh --max-hands 1 --process-width 420 --light-draw
```

Useful performance flags:

```text
--fast                Old laptop mode
--process-width 480   Resize before ML; lower is faster
--max-hands 1         Track one hand only
--model-complexity 0  Faster hand model
--face-mesh-every 6   Run FaceMesh less often
--no-face-mesh        Disable blink/smile/mouth analysis
--light-draw          Draw less detail
```

---

## Controls

```text
q / Esc   quit
r         reset counters
h         toggle help text
f         toggle light drawing
```

---

## Accuracy notes

This app uses a normal RGB camera, not a depth camera.

- Hit detection is an approximation based on hand growth and movement toward the camera.
- Person count is face-based, not full-body detection.
- Teeth visibility is a brightness/geometry hint, not real teeth counting.
- Sign-language output is a small gesture dictionary, not a real translator.
- Fast hand motion, bad lighting, motion blur, camera angle, and occlusion can reduce accuracy.

---

## Test

The unit tests cover the dependency-light math and gesture logic:

```bash
pytest -q
```

Compile check:

```bash
python -m py_compile app.py vision_core.py
```

---

## Project structure

```text
impact_vision_xr/
  app.py                 # main OpenCV + MediaPipe app
  vision_core.py          # testable geometry, gestures, blink logic
  tests/
    test_vision_core.py
  requirements.txt
  README.md
  LICENSE
  NOTICE
  .gitignore
```

---

## GitHub publishing

```bash
git init
git add .
git commit -m "Initial source-available release"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/impact-vision-xr.git
git push -u origin main
```

Because the license is restrictive, GitHub may not label this as an open-source project. That is intentional.

---

## Legal note

This repository uses a custom source-available license. It is designed to make reuse difficult without your permission, but it is not legal advice. For serious commercial protection, ask a lawyer to review the license text before publishing.

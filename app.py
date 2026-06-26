from __future__ import annotations

import argparse
import glob
import os
import queue
import random
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp

from vision_core import (
    Box,
    BlinkCounter,
    HandGestureTracker,
    Point,
    analyze_face_mesh,
    make_hand_snapshot,
    normalized_landmarks,
)

TITLE = "Impact Vision XR - webcam combat + gesture lab"


@dataclass
class Spark:
    x: float
    y: float
    vx: float
    vy: float
    ttl: float
    born: float
    radius: int


class ParticleSystem:
    def __init__(self) -> None:
        self.sparks: list[Spark] = []

    def burst(self, x: int, y: int, count: int = 18, power: float = 1.0) -> None:
        now = time.perf_counter()
        for _ in range(count):
            angle = random.uniform(0, 6.28318)
            speed = random.uniform(60, 240) * power
            self.sparks.append(
                Spark(
                    x=float(x),
                    y=float(y),
                    vx=speed * random.uniform(-1.0, 1.0),
                    vy=speed * random.uniform(-1.0, 1.0),
                    ttl=random.uniform(0.25, 0.75),
                    born=now,
                    radius=random.randint(2, 6),
                )
            )

    def draw(self, frame) -> None:
        now = time.perf_counter()
        height, width = frame.shape[:2]
        alive: list[Spark] = []
        for s in self.sparks:
            age = now - s.born
            if age > s.ttl:
                continue
            s.x += s.vx * 0.016
            s.y += s.vy * 0.016
            s.vy += 9.0
            if -20 <= s.x <= width + 20 and -20 <= s.y <= height + 20:
                fade = max(0.0, 1.0 - age / s.ttl)
                radius = max(1, int(s.radius * fade))
                cv2.circle(frame, (int(s.x), int(s.y)), radius, (0, 255, 255), -1, cv2.LINE_AA)
                alive.append(s)
        self.sparks = alive


class LatestFrameCamera:
    """Threaded camera reader that always keeps only the newest frame.

    This reduces IP-camera lag on slow laptops because the ML loop does not get
    stuck processing old buffered frames.
    """

    def __init__(self, source: Any, width: int, height: int) -> None:
        self.source = normalize_source(source)
        self.width = width
        self.height = height
        self._cap = self._open()
        self._frame = None
        self._ok = False
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._reader, daemon=True)

    def _open(self) -> cv2.VideoCapture:
        cap = open_camera(self.source, self.width, self.height)
        if not cap.isOpened():
            raise RuntimeError(build_camera_error_message(self.source))
        return cap

    def start(self) -> "LatestFrameCamera":
        self._thread.start()
        return self

    def read(self):
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ok, self._frame.copy()

    def stop(self) -> None:
        self._stopped.set()
        self._thread.join(timeout=1.5)
        self._cap.release()

    def _reader(self) -> None:
        failures = 0
        while not self._stopped.is_set():
            ok, frame = self._cap.read()
            if ok and frame is not None:
                failures = 0
                with self._lock:
                    self._ok = True
                    self._frame = frame
                continue

            failures += 1
            if is_url_source(self.source) and failures % 45 == 0:
                self._cap.release()
                time.sleep(0.4)
                self._cap = open_camera(self.source, self.width, self.height)
            time.sleep(0.02)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Realtime webcam/IP-camera face, hand, gesture, and AR effects lab.")
    parser.add_argument("--camera", type=int, default=0, help="Local camera index.")
    parser.add_argument("--source", default=None, help="Camera index or IP stream URL, e.g. http://192.168.1.34:8080/video")
    parser.add_argument("--width", type=int, default=960, help="Requested capture width.")
    parser.add_argument("--height", type=int, default=540, help="Requested capture height.")
    parser.add_argument("--process-width", type=int, default=640, help="Resize frames to this width before ML. Lower = faster.")
    parser.add_argument("--max-hands", type=int, default=2, help="Maximum hands to track.")
    parser.add_argument("--model-complexity", type=int, default=0, choices=[0, 1], help="0 is faster, 1 is more accurate.")
    parser.add_argument("--sensitivity", type=float, default=1.0, help="Hit sensitivity: 0.5 strict, 1 normal, 2 easy.")
    parser.add_argument("--face-mesh-every", type=int, default=3, help="Run FaceMesh every N frames. Higher = faster.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable selfie mirror mode.")
    parser.add_argument("--no-face", action="store_true", help="Disable face detection.")
    parser.add_argument("--no-face-mesh", action="store_true", help="Disable blink/smile/mouth analysis.")
    parser.add_argument("--no-hands", action="store_true", help="Disable hand tracking.")
    parser.add_argument("--light-draw", action="store_true", help="Draw less landmark detail for speed.")
    parser.add_argument("--fast", action="store_true", help="Old-laptop mode: smaller frame, one hand, lower face mesh rate, light drawing.")
    parser.add_argument("--beep", action="store_true", help="Terminal beep on snap/hit events.")
    parser.add_argument("--list-cameras", action="store_true", help="Probe local camera indexes and exit.")
    return parser.parse_args()


def apply_fast_mode(args: argparse.Namespace) -> argparse.Namespace:
    if args.fast:
        args.width = min(args.width, 640)
        args.height = min(args.height, 360)
        args.process_width = min(args.process_width, 480)
        args.max_hands = min(args.max_hands, 1)
        args.model_complexity = 0
        args.face_mesh_every = max(args.face_mesh_every, 6)
        args.light_draw = True
    return args


def is_url_source(source: Any) -> bool:
    return isinstance(source, str) and source.startswith(("http://", "https://", "rtsp://", "rtmp://"))


def normalize_source(source: Any) -> Any:
    if isinstance(source, str):
        source = source.strip()
        if source.isdigit():
            return int(source)
    return source


def open_camera(source: Any, width: int, height: int) -> cv2.VideoCapture:
    source = normalize_source(source)
    if is_url_source(source):
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    if os.name == "nt":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
    elif sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(source)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def build_camera_error_message(source: Any) -> str:
    return (
        "Could not open camera source.\n\n"
        f"Source tried: {source}\n\n"
        "Local webcam checks:\n"
        "  python app.py --list-cameras\n"
        "  v4l2-ctl --list-devices\n"
        "  lsusb\n\n"
        "Phone/IP webcam example:\n"
        '  python app.py --source "http://PHONE_IP:8080/video"\n\n'
        "Test the URL in your browser first. Do not use sudo inside a virtualenv."
    )


def probe_cameras(width: int, height: int, max_index: int = 10) -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"Platform: {sys.platform}")
    if sys.platform.startswith("linux"):
        devices = sorted(glob.glob("/dev/video*"))
        print("Linux video devices:", ", ".join(devices) if devices else "none found")
    for i in range(max_index):
        cap = open_camera(i, width, height)
        opened = cap.isOpened()
        grabbed = False
        if opened:
            grabbed, frame = cap.read()
            grabbed = bool(grabbed and frame is not None)
        cap.release()
        print(f"camera {i}: {'OK' if opened and grabbed else 'not usable'}")


def resize_for_processing(frame, process_width: int):
    h, w = frame.shape[:2]
    if process_width <= 0 or w <= process_width:
        return frame
    scale = process_width / float(w)
    return cv2.resize(frame, (process_width, int(h * scale)), interpolation=cv2.INTER_AREA)


def px(point: Point, width: int, height: int) -> tuple[int, int]:
    return int(point.x * width), int(point.y * height)


def box_px(box: Box, width: int, height: int) -> tuple[int, int, int, int]:
    return int(box.left * width), int(box.top * height), int(box.right * width), int(box.bottom * height)


def draw_text(frame, text: str, x: int, y: int, scale: float = 0.62, color=(240, 240, 240), thickness: int = 2) -> None:
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (15, 15, 15), thickness + 3, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def draw_panel(frame, lines: list[str], x: int = 14, y: int = 18) -> None:
    if not lines:
        return
    line_h = 24
    width = max(220, max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for line in lines) + 28)
    height = line_h * len(lines) + 16
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.38, frame, 0.62, 0, frame)
    for i, line in enumerate(lines):
        draw_text(frame, line, x + 12, y + 26 + i * line_h, 0.55, (235, 235, 235), 1)


def draw_target(frame, target: Box, active: bool) -> None:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box_px(target, w, h)
    color = (80, 255, 120) if active else (80, 210, 255)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    cv2.addWeighted(overlay, 0.10, frame, 0.90, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    draw_text(frame, "XR HIT ZONE", x1 + 12, y1 + 28, 0.60, color, 2)


def draw_sword(frame, grip: Point, angle_degrees: float, strength: float = 1.0) -> None:
    h, w = frame.shape[:2]
    gx, gy = px(grip, w, h)
    # Convert angle to a direction vector in pixels.
    import math

    ang = math.radians(angle_degrees - 90)
    dx = math.cos(ang)
    dy = math.sin(ang)
    length = int(min(w, h) * (0.34 + 0.12 * strength))
    handle_len = int(min(w, h) * 0.07)

    tip = (int(gx + dx * length), int(gy + dy * length))
    guard_a = (int(gx - dy * handle_len), int(gy + dx * handle_len))
    guard_b = (int(gx + dy * handle_len), int(gy - dx * handle_len))
    pommel = (int(gx - dx * handle_len * 0.7), int(gy - dy * handle_len * 0.7))

    cv2.line(frame, pommel, (gx, gy), (80, 80, 80), 10, cv2.LINE_AA)
    cv2.line(frame, guard_a, guard_b, (60, 220, 255), 7, cv2.LINE_AA)
    cv2.line(frame, (gx, gy), tip, (230, 240, 255), 9, cv2.LINE_AA)
    cv2.line(frame, (gx, gy), tip, (120, 220, 255), 3, cv2.LINE_AA)
    cv2.circle(frame, tip, 5, (255, 255, 255), -1, cv2.LINE_AA)


def mouth_brightness(frame, face_points: list[Point]) -> float | None:
    if len(face_points) < 468:
        return None
    h, w = frame.shape[:2]
    ids = [61, 291, 13, 14, 78, 308]
    xs = [int(face_points[i].x * w) for i in ids]
    ys = [int(face_points[i].y * h) for i in ids]
    x1, x2 = max(0, min(xs)), min(w, max(xs))
    y1, y2 = max(0, min(ys)), min(h, max(ys))
    if x2 <= x1 or y2 <= y1:
        return None
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return float(gray.mean() / 255.0)


def safe_mediapipe_solutions():
    if hasattr(mp, "solutions"):
        return mp.solutions
    raise RuntimeError(
        "Your MediaPipe install has no legacy `mp.solutions` API. "
        "Use Python 3.10-3.12 and `pip install mediapipe==0.10.21`, then recreate the venv."
    )


def main() -> None:
    args = apply_fast_mode(parse_args())
    if args.list_cameras:
        probe_cameras(args.width, args.height)
        return

    source = args.source if args.source is not None else args.camera
    camera = LatestFrameCamera(source, args.width, args.height).start()
    print(f"Camera source opened: {source}")
    print("Keys: q/esc quit | r reset | h help | f fast/light draw toggle")

    solutions = safe_mediapipe_solutions()
    mp_hands = solutions.hands
    mp_face_detection = solutions.face_detection
    mp_face_mesh = solutions.face_mesh
    mp_draw = solutions.drawing_utils
    mp_styles = solutions.drawing_styles

    trackers: dict[str, HandGestureTracker] = defaultdict(lambda: HandGestureTracker(hit_sensitivity=args.sensitivity))
    blink_counter = BlinkCounter()
    particles = ParticleSystem()

    hit_count = 0
    snap_count = 0
    wave_count = 0
    frame_index = 0
    help_visible = True
    flash_until = 0.0
    flash_text = ""
    last_face_metrics = None
    last_face_count = 0
    fps = 0.0
    last_t = time.perf_counter()
    target = Box(0.34, 0.23, 0.66, 0.76)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=args.max_hands,
        model_complexity=args.model_complexity,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    ) as hands, mp_face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.55,
    ) as face_detection, mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    ) as face_mesh:
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)

        while True:
            ok, raw = camera.read()
            if not ok or raw is None:
                time.sleep(0.02)
                continue

            frame = resize_for_processing(raw, args.process_width)
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = now - last_t
            last_t = now
            fps = fps * 0.90 + (1.0 / max(dt, 1e-3)) * 0.10
            frame_index += 1

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False

            hand_results = None if args.no_hands else hands.process(rgb)
            face_results = None if args.no_face else face_detection.process(rgb)

            run_mesh = (not args.no_face_mesh) and (frame_index % max(1, args.face_mesh_every) == 0)
            mesh_results = face_mesh.process(rgb) if run_mesh else None
            rgb.flags.writeable = True

            active_target = time.perf_counter() < flash_until
            draw_target(frame, target, active_target)

            # Face count / person proxy. This is intentionally a face counter, not
            # a fake full-body detector.
            last_face_count = 0
            if face_results and face_results.detections:
                last_face_count = len(face_results.detections)
                for det in face_results.detections:
                    if not args.light_draw:
                        mp_draw.draw_detection(frame, det)

            # Face mesh analysis: blink/smile/mouth/teeth visibility.
            if mesh_results and mesh_results.multi_face_landmarks:
                face_lms = mesh_results.multi_face_landmarks[0]
                if not args.light_draw:
                    mp_draw.draw_landmarks(
                        image=frame,
                        landmark_list=face_lms,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_styles.get_default_face_mesh_contours_style(),
                    )
                face_points = normalized_landmarks(face_lms.landmark)
                brightness = mouth_brightness(frame, face_points)
                last_face_metrics = analyze_face_mesh(face_points, blink_counter, brightness)

            if hand_results and hand_results.multi_hand_landmarks:
                handedness_list = hand_results.multi_handedness or []
                for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                    if not args.light_draw:
                        mp_draw.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_styles.get_default_hand_landmarks_style(),
                            mp_styles.get_default_hand_connections_style(),
                        )

                    points = normalized_landmarks(hand_landmarks.landmark, expected=21)
                    snapshot = make_hand_snapshot(points, timestamp=now)
                    label = f"hand-{idx}"
                    if idx < len(handedness_list) and handedness_list[idx].classification:
                        label = handedness_list[idx].classification[0].label

                    analysis = trackers[label].update(label, snapshot, target)
                    x1, y1, x2, y2 = box_px(snapshot.bbox, w, h)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 255, 180), 2)
                    ix, iy = px(snapshot.index_tip, w, h)
                    cv2.circle(frame, (ix, iy), 8, (0, 255, 255), -1, cv2.LINE_AA)

                    draw_text(frame, f"{label}: {snapshot.finger_state.count} fingers | {analysis.static_gesture}", x1, max(28, y1 - 14), 0.55, (70, 255, 180), 2)
                    draw_text(frame, f"sign hint: {analysis.sign_hint}", x1, min(h - 14, y2 + 22), 0.48, (220, 220, 220), 1)

                    if analysis.static_gesture in {"sword grip", "fist", "point"}:
                        draw_sword(frame, snapshot.wrist, analysis.sword_angle_degrees, strength=0.75 + snapshot.bbox.area * 3)

                    if analysis.hit_event.hit:
                        hit_count += 1
                        flash_until = now + 0.25
                        flash_text = analysis.hit_event.reason.upper()
                        particles.burst(ix, iy, count=26, power=1.25)
                        if args.beep:
                            print("\a", end="", flush=True)

                    for event in analysis.gesture_events:
                        if event.name == "snap":
                            snap_count += 1
                            flash_until = now + 0.22
                            flash_text = "FINGER SNAP"
                            sx, sy = px(snapshot.middle_tip, w, h)
                            particles.burst(sx, sy, count=34, power=1.5)
                            if args.beep:
                                print("\a", end="", flush=True)
                        elif event.name == "wave":
                            wave_count += 1
                            flash_until = now + 0.22
                            flash_text = "WAVE DETECTED"
                            particles.burst(ix, iy, count=12, power=0.7)

            if now < flash_until:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (40, 255, 120), -1)
                cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
                draw_text(frame, flash_text, max(20, w // 2 - 190), h // 2, 1.12, (80, 255, 120), 3)

            particles.draw(frame)

            lines = [
                f"FPS {fps:04.1f}",
                f"HITS {hit_count} | SNAPS {snap_count} | WAVES {wave_count}",
                f"FACES/PERSONS* {last_face_count}",
            ]
            if last_face_metrics:
                lines.extend(
                    [
                        f"BLINKS {last_face_metrics.blink_count} | EAR {last_face_metrics.avg_ear:.2f}",
                        f"FACE {last_face_metrics.expression_hint}",
                        f"SMILE {last_face_metrics.smile_score:.2f} | MOUTH {last_face_metrics.mouth_open:.2f}",
                        f"TEETH {last_face_metrics.teeth_visibility_hint}",
                    ]
                )
            if help_visible:
                lines.extend(
                    [
                        "*person count is face-based proxy",
                        "snap: thumb+middle pinch then release",
                        "sword: make fist/point/grip",
                        "keys: q quit | r reset | h help | f light draw",
                    ]
                )
            draw_panel(frame, lines)

            cv2.imshow(TITLE, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("h"):
                help_visible = not help_visible
            if key == ord("f"):
                args.light_draw = not args.light_draw
            if key == ord("r"):
                hit_count = snap_count = wave_count = 0
                blink_counter.reset()
                for tracker in trackers.values():
                    tracker.reset()

    camera.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

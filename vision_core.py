"""
Dependency-light math, gesture, blink, and effect logic for Impact Vision XR.

This file intentionally avoids OpenCV and MediaPipe imports so it can be tested
on machines with no webcam and no heavy ML packages installed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import atan2, degrees, hypot
from time import monotonic
from typing import Deque, Iterable, Sequence


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True)
class Box:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Point:
        return Point((self.left + self.right) / 2.0, (self.top + self.bottom) / 2.0)


@dataclass(frozen=True)
class FingerState:
    thumb: bool
    index: bool
    middle: bool
    ring: bool
    pinky: bool

    @property
    def count(self) -> int:
        return sum((self.thumb, self.index, self.middle, self.ring, self.pinky))

    def as_tuple(self) -> tuple[bool, bool, bool, bool, bool]:
        return self.thumb, self.index, self.middle, self.ring, self.pinky

    def names(self) -> list[str]:
        labels = ["thumb", "index", "middle", "ring", "pinky"]
        return [name for name, up in zip(labels, self.as_tuple()) if up]


@dataclass(frozen=True)
class HandSnapshot:
    points: list[Point]
    center: Point
    bbox: Box
    finger_state: FingerState
    wrist: Point
    thumb_tip: Point
    index_tip: Point
    middle_tip: Point
    ring_tip: Point
    pinky_tip: Point
    palm_size: float
    timestamp: float


@dataclass(frozen=True)
class HitEvent:
    hit: bool
    confidence: float
    reason: str


@dataclass(frozen=True)
class GestureEvent:
    name: str
    confidence: float = 1.0
    message: str = ""


@dataclass(frozen=True)
class HandAnalysis:
    label: str
    snapshot: HandSnapshot
    static_gesture: str
    sign_hint: str
    hit_event: HitEvent
    gesture_events: list[GestureEvent]
    sword_angle_degrees: float


@dataclass(frozen=True)
class FaceMetrics:
    blink_count: int
    left_ear: float
    right_ear: float
    avg_ear: float
    mouth_open: float
    smile_score: float
    head_tilt_degrees: float
    expression_hint: str
    teeth_visibility_hint: str


# MediaPipe hand landmark ids.
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

FINGER_TESTS = {
    "thumb": (THUMB_TIP, THUMB_IP),
    "index": (INDEX_TIP, INDEX_PIP),
    "middle": (MIDDLE_TIP, MIDDLE_PIP),
    "ring": (RING_TIP, RING_PIP),
    "pinky": (PINKY_TIP, PINKY_PIP),
}

# MediaPipe Face Mesh indices for simple metrics.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
FACE_LEFT = 234
FACE_RIGHT = 454
NOSE_TIP = 1


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def distance(a: Point, b: Point) -> float:
    return hypot(a.x - b.x, a.y - b.y)


def angle_between(a: Point, b: Point) -> float:
    return degrees(atan2(b.y - a.y, b.x - a.x))


def bbox_from_points(points: Sequence[Point], padding: float = 0.025) -> Box:
    if not points:
        raise ValueError("bbox_from_points() needs at least one point")
    return Box(
        left=clamp(min(p.x for p in points) - padding),
        top=clamp(min(p.y for p in points) - padding),
        right=clamp(max(p.x for p in points) + padding),
        bottom=clamp(max(p.y for p in points) + padding),
    )


def point_in_box(point: Point, box: Box) -> bool:
    return box.left <= point.x <= box.right and box.top <= point.y <= box.bottom


def normalized_landmarks(raw_landmarks: Iterable[object], expected: int | None = None) -> list[Point]:
    points = [Point(float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0))) for lm in raw_landmarks]
    if expected is not None and len(points) != expected:
        raise ValueError(f"Expected {expected} landmarks, got {len(points)}")
    return points


def _is_finger_extended(points: Sequence[Point], tip_id: int, joint_id: int) -> bool:
    # Rotation-tolerant extension test: compare wrist-to-tip distance against
    # wrist-to-joint distance instead of only using y coordinates.
    wrist = points[WRIST]
    tip_distance = distance(wrist, points[tip_id])
    joint_distance = distance(wrist, points[joint_id])
    return tip_distance > joint_distance * 1.12


def count_fingers(points: Sequence[Point]) -> FingerState:
    if len(points) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(points)}")
    states = {
        name: _is_finger_extended(points, tip_id, joint_id)
        for name, (tip_id, joint_id) in FINGER_TESTS.items()
    }
    return FingerState(
        thumb=states["thumb"],
        index=states["index"],
        middle=states["middle"],
        ring=states["ring"],
        pinky=states["pinky"],
    )


def make_hand_snapshot(points: Sequence[Point], timestamp: float | None = None) -> HandSnapshot:
    if len(points) != 21:
        raise ValueError(f"Expected 21 hand landmarks, got {len(points)}")
    pts = list(points)
    bbox = bbox_from_points(pts)
    palm_size = max(distance(pts[WRIST], pts[MIDDLE_MCP]), bbox.width, bbox.height, 1e-6)
    return HandSnapshot(
        points=pts,
        center=bbox.center,
        bbox=bbox,
        finger_state=count_fingers(pts),
        wrist=pts[WRIST],
        thumb_tip=pts[THUMB_TIP],
        index_tip=pts[INDEX_TIP],
        middle_tip=pts[MIDDLE_TIP],
        ring_tip=pts[RING_TIP],
        pinky_tip=pts[PINKY_TIP],
        palm_size=palm_size,
        timestamp=monotonic() if timestamp is None else timestamp,
    )


class HitDetector:
    """Monocular webcam hit/punch detector based on apparent hand growth."""

    def __init__(
        self,
        *,
        approach_velocity_threshold: float = 0.55,
        min_area_for_hit: float = 0.045,
        cooldown_seconds: float = 0.42,
        sensitivity: float = 1.0,
    ) -> None:
        self.approach_velocity_threshold = approach_velocity_threshold / max(0.1, sensitivity)
        self.min_area_for_hit = min_area_for_hit / max(0.2, sensitivity)
        self.cooldown_seconds = cooldown_seconds
        self._previous: HandSnapshot | None = None
        self._last_hit_time = -10_000.0

    def reset(self) -> None:
        self._previous = None
        self._last_hit_time = -10_000.0

    def update(self, current: HandSnapshot, target: Box) -> HitEvent:
        previous = self._previous
        self._previous = current
        if previous is None:
            return HitEvent(False, 0.0, "warming up")

        dt = max(1e-3, current.timestamp - previous.timestamp)
        area_velocity = (current.bbox.area - previous.bbox.area) / dt
        center_speed = distance(current.center, previous.center) / dt
        in_target = point_in_box(current.index_tip, target) or point_in_box(current.center, target)
        close_enough = current.bbox.area >= self.min_area_for_hit
        cooldown_ok = (current.timestamp - self._last_hit_time) >= self.cooldown_seconds

        approach_score = clamp(area_velocity / max(1e-3, self.approach_velocity_threshold))
        speed_bonus = clamp(center_speed / 2.2) * 0.20
        target_bonus = 0.25 if in_target else 0.0
        close_bonus = 0.20 if close_enough else 0.0
        confidence = clamp(approach_score * 0.65 + speed_bonus + target_bonus + close_bonus)

        if not cooldown_ok:
            return HitEvent(False, confidence, "cooldown")
        if not in_target:
            return HitEvent(False, confidence, "outside target")
        if not close_enough:
            return HitEvent(False, confidence, "hand too far")
        if area_velocity < self.approach_velocity_threshold:
            return HitEvent(False, confidence, "not moving toward screen")

        self._last_hit_time = current.timestamp
        if current.finger_state.count <= 1:
            reason = "jab/tap hit"
        elif current.finger_state.count >= 4:
            reason = "open-palm hit"
        else:
            reason = "punch hit"
        return HitEvent(True, confidence, reason)


def classify_static_gesture(snapshot: HandSnapshot) -> str:
    fs = snapshot.finger_state
    thumb_index_gap = distance(snapshot.thumb_tip, snapshot.index_tip) / snapshot.palm_size

    if fs.count == 0:
        return "fist"
    if fs.count == 5:
        return "open palm"
    if fs.index and fs.middle and not fs.ring and not fs.pinky:
        return "peace"
    if fs.index and not fs.middle and not fs.ring and not fs.pinky:
        return "point"
    if fs.thumb and fs.index and fs.pinky and not fs.middle and not fs.ring:
        return "i love you"
    if thumb_index_gap < 0.42 and fs.middle and fs.ring and fs.pinky:
        return "ok"
    if fs.count <= 1:
        return "sword grip"
    return f"{fs.count} fingers"


def sign_hint_from_gesture(static_gesture: str) -> str:
    # This is a small gesture dictionary, not a real sign-language model.
    return {
        "open palm": "HELLO / STOP",
        "fist": "YES / POWER",
        "peace": "V / PEACE",
        "point": "POINT",
        "i love you": "I-LOVE-YOU",
        "ok": "OK",
        "sword grip": "GRIP",
    }.get(static_gesture, "UNKNOWN")


def sword_angle(snapshot: HandSnapshot) -> float:
    # Blade follows palm axis: wrist -> middle MCP. The drawn blade extends
    # beyond the knuckles, so it looks like the user is holding it.
    return angle_between(snapshot.wrist, snapshot.points[MIDDLE_MCP])


class SnapDetector:
    """Detect thumb/middle pinch-and-release as a finger snap."""

    def __init__(self, *, close_threshold: float = 0.38, release_threshold: float = 0.54, cooldown: float = 0.75) -> None:
        self.close_threshold = close_threshold
        self.release_threshold = release_threshold
        self.cooldown = cooldown
        self._armed_at: float | None = None
        self._last_gap = 10.0
        self._last_time = 0.0
        self._last_snap_time = -10_000.0

    def reset(self) -> None:
        self._armed_at = None
        self._last_gap = 10.0
        self._last_time = 0.0
        self._last_snap_time = -10_000.0

    def update(self, snapshot: HandSnapshot) -> GestureEvent | None:
        now = snapshot.timestamp
        gap = distance(snapshot.thumb_tip, snapshot.middle_tip) / snapshot.palm_size
        dt = max(1e-3, now - self._last_time) if self._last_time else 1.0
        opening_velocity = (gap - self._last_gap) / dt

        if gap < self.close_threshold:
            self._armed_at = now

        armed_recently = self._armed_at is not None and (now - self._armed_at) < 0.45
        cooldown_ok = (now - self._last_snap_time) > self.cooldown

        if armed_recently and cooldown_ok and gap > self.release_threshold and opening_velocity > 1.8:
            self._last_snap_time = now
            self._armed_at = None
            self._last_gap = gap
            self._last_time = now
            return GestureEvent("snap", clamp(opening_velocity / 5.0), "SNAP!")

        self._last_gap = gap
        self._last_time = now
        return None


class WaveDetector:
    """Detect quick left-right open-palm movement."""

    def __init__(self, *, window_seconds: float = 0.80, min_swings: int = 2, cooldown: float = 1.0) -> None:
        self.window_seconds = window_seconds
        self.min_swings = min_swings
        self.cooldown = cooldown
        self._history: Deque[tuple[float, float]] = deque(maxlen=24)
        self._last_wave_time = -10_000.0

    def reset(self) -> None:
        self._history.clear()
        self._last_wave_time = -10_000.0

    def update(self, snapshot: HandSnapshot) -> GestureEvent | None:
        now = snapshot.timestamp
        if snapshot.finger_state.count < 4:
            self._history.clear()
            return None

        self._history.append((now, snapshot.center.x))
        while self._history and now - self._history[0][0] > self.window_seconds:
            self._history.popleft()

        if len(self._history) < 6 or now - self._last_wave_time < self.cooldown:
            return None

        xs = [x for _, x in self._history]
        if max(xs) - min(xs) < 0.10:
            return None

        diffs = [b - a for a, b in zip(xs, xs[1:])]
        signs = [1 if d > 0.012 else -1 if d < -0.012 else 0 for d in diffs]
        flips = 0
        prev = 0
        for s in signs:
            if s and prev and s != prev:
                flips += 1
            if s:
                prev = s

        if flips >= self.min_swings:
            self._last_wave_time = now
            return GestureEvent("wave", 0.85, "WAVE")
        return None


class HandGestureTracker:
    def __init__(self, *, hit_sensitivity: float = 1.0) -> None:
        self.hit = HitDetector(sensitivity=hit_sensitivity)
        self.snap = SnapDetector()
        self.wave = WaveDetector()

    def reset(self) -> None:
        self.hit.reset()
        self.snap.reset()
        self.wave.reset()

    def update(self, label: str, snapshot: HandSnapshot, target: Box) -> HandAnalysis:
        static = classify_static_gesture(snapshot)
        events: list[GestureEvent] = []
        snap = self.snap.update(snapshot)
        wave = self.wave.update(snapshot)
        if snap:
            events.append(snap)
        if wave:
            events.append(wave)
        hit_event = self.hit.update(snapshot, target)
        return HandAnalysis(
            label=label,
            snapshot=snapshot,
            static_gesture=static,
            sign_hint=sign_hint_from_gesture(static),
            hit_event=hit_event,
            gesture_events=events,
            sword_angle_degrees=sword_angle(snapshot),
        )


def eye_aspect_ratio(points: Sequence[Point], eye: tuple[int, int, int, int, int, int]) -> float:
    p1, p2, p3, p4, p5, p6 = [points[i] for i in eye]
    vertical = distance(p2, p6) + distance(p3, p5)
    horizontal = 2.0 * max(distance(p1, p4), 1e-6)
    return vertical / horizontal


class BlinkCounter:
    def __init__(self, *, threshold: float = 0.205, min_closed_frames: int = 2) -> None:
        self.threshold = threshold
        self.min_closed_frames = min_closed_frames
        self.count = 0
        self._closed_frames = 0
        self._was_closed = False

    def reset(self) -> None:
        self.count = 0
        self._closed_frames = 0
        self._was_closed = False

    def update(self, avg_ear: float) -> bool:
        closed = avg_ear < self.threshold
        blinked = False
        if closed:
            self._closed_frames += 1
        else:
            if self._was_closed and self._closed_frames >= self.min_closed_frames:
                self.count += 1
                blinked = True
            self._closed_frames = 0
        self._was_closed = closed
        return blinked


def analyze_face_mesh(points: Sequence[Point], blink_counter: BlinkCounter, teeth_brightness: float | None = None) -> FaceMetrics:
    if len(points) < 468:
        raise ValueError(f"Expected at least 468 face landmarks, got {len(points)}")

    left_ear = eye_aspect_ratio(points, LEFT_EYE)
    right_ear = eye_aspect_ratio(points, RIGHT_EYE)
    avg_ear = (left_ear + right_ear) / 2.0
    blink_counter.update(avg_ear)

    face_width = max(distance(points[FACE_LEFT], points[FACE_RIGHT]), 1e-6)
    mouth_width = distance(points[MOUTH_LEFT], points[MOUTH_RIGHT])
    mouth_height = distance(points[MOUTH_TOP], points[MOUTH_BOTTOM])
    mouth_open = clamp((mouth_height / face_width - 0.015) / 0.10)
    smile_score = clamp((mouth_width / face_width - 0.36) / 0.22)
    head_tilt = angle_between(points[FACE_LEFT], points[FACE_RIGHT])

    if mouth_open > 0.55 and smile_score > 0.45:
        expression = "big smile / talking"
    elif smile_score > 0.55:
        expression = "smiling"
    elif mouth_open > 0.55:
        expression = "mouth open"
    elif avg_ear < blink_counter.threshold:
        expression = "eyes closed"
    else:
        expression = "neutral"

    if teeth_brightness is None or mouth_open < 0.20:
        teeth_hint = "unknown"
    elif teeth_brightness > 0.62 and mouth_open > 0.35:
        teeth_hint = "bright teeth visible"
    elif teeth_brightness > 0.45 and mouth_open > 0.30:
        teeth_hint = "some teeth visible"
    else:
        teeth_hint = "not clearly visible"

    return FaceMetrics(
        blink_count=blink_counter.count,
        left_ear=left_ear,
        right_ear=right_ear,
        avg_ear=avg_ear,
        mouth_open=mouth_open,
        smile_score=smile_score,
        head_tilt_degrees=head_tilt,
        expression_hint=expression,
        teeth_visibility_hint=teeth_hint,
    )

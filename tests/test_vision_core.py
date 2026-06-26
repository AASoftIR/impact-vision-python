from __future__ import annotations

from types import SimpleNamespace

from vision_core import (
    BlinkCounter,
    Box,
    Point,
    SnapDetector,
    analyze_face_mesh,
    classify_static_gesture,
    count_fingers,
    make_hand_snapshot,
)


def hand_points(open_hand: bool = True):
    pts = [Point(0.5, 0.8) for _ in range(21)]
    pts[0] = Point(0.50, 0.80)
    pts[1] = Point(0.43, 0.70)
    pts[2] = Point(0.36, 0.61)
    pts[3] = Point(0.31, 0.55)
    pts[4] = Point(0.25, 0.48 if open_hand else 0.68)
    # mcp, pip, dip, tip for four fingers
    for base, x in [(5, 0.42), (9, 0.50), (13, 0.58), (17, 0.66)]:
        pts[base] = Point(x, 0.62)
        pts[base + 1] = Point(x, 0.50)
        pts[base + 2] = Point(x, 0.40 if open_hand else 0.66)
        pts[base + 3] = Point(x, 0.28 if open_hand else 0.70)
    return pts


def test_open_hand_counts_five():
    fs = count_fingers(hand_points(open_hand=True))
    assert fs.count == 5
    assert classify_static_gesture(make_hand_snapshot(hand_points(True), timestamp=1.0)) == "open palm"


def test_closed_hand_is_fist_or_grip():
    snap = make_hand_snapshot(hand_points(open_hand=False), timestamp=1.0)
    assert snap.finger_state.count == 0
    assert classify_static_gesture(snap) in {"fist", "sword grip"}


def test_snap_detector_fires_on_pinch_release():
    pts = hand_points(open_hand=False)
    detector = SnapDetector()

    # Pinch thumb and middle.
    pts[4] = Point(0.50, 0.55)
    pts[12] = Point(0.51, 0.55)
    event1 = detector.update(make_hand_snapshot(pts, timestamp=1.0))
    assert event1 is None

    # Sudden release.
    pts[12] = Point(0.70, 0.35)
    event2 = detector.update(make_hand_snapshot(pts, timestamp=1.1))
    assert event2 is not None
    assert event2.name == "snap"


def test_face_blink_counter_math():
    pts = [Point(0.5, 0.5) for _ in range(468)]
    # left eye: p1,p2,p3,p4,p5,p6
    pts[33] = Point(0.30, 0.40)
    pts[160] = Point(0.35, 0.37)
    pts[158] = Point(0.40, 0.37)
    pts[133] = Point(0.50, 0.40)
    pts[153] = Point(0.40, 0.43)
    pts[144] = Point(0.35, 0.43)
    # right eye
    pts[362] = Point(0.55, 0.40)
    pts[385] = Point(0.60, 0.37)
    pts[387] = Point(0.65, 0.37)
    pts[263] = Point(0.75, 0.40)
    pts[373] = Point(0.65, 0.43)
    pts[380] = Point(0.60, 0.43)
    # face/mouth
    pts[234] = Point(0.25, 0.50)
    pts[454] = Point(0.75, 0.50)
    pts[61] = Point(0.40, 0.70)
    pts[291] = Point(0.60, 0.70)
    pts[13] = Point(0.50, 0.68)
    pts[14] = Point(0.50, 0.75)

    bc = BlinkCounter(threshold=0.22, min_closed_frames=1)
    metrics = analyze_face_mesh(pts, bc, teeth_brightness=0.7)
    assert metrics.avg_ear > 0.2
    assert metrics.mouth_open > 0.0

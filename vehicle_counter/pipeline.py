"""
Vehicle counting with classical image processing.

Pipeline for every frame:
  1. read frame (resized to a fixed width)
  2. grayscale + Gaussian blur
  3. background subtraction (one of four methods)
  4. threshold to a binary mask
  5. morphology: open (remove specks), close (fill holes), dilate (join pieces)
  6. contours, keep those with area >= min_area
  7. track each blob's centroid across frames (nearest-neighbour matching)
  8. count a track once, the first time its centroid crosses the counting line

Only blobs inside the region of interest (ROI) are used, so overlays
(timestamps) and roads we are not counting can be ignored.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

METHODS = ["Frame differencing", "Running average", "MOG2", "KNN"]


@dataclass
class Settings:
    """Processing settings. Same defaults are used for every clip."""
    resize_width: int = 640
    blur_size: int = 5          # Gaussian kernel (odd)
    diff_thresh: int = 25       # threshold for frame differencing / running average
    morph_size: int = 5         # morphology kernel size
    min_area: int = 800         # smallest blob (pixels, at resize_width) kept as a vehicle
    max_distance: int = 60      # max centroid jump between frames for the same vehicle
    max_missing: int = 10       # frames a track may be unseen before it is dropped
    warmup_frames: int = 30     # frames used to learn the background before counting
    run_avg_alpha: float = 0.02 # running-average learning rate
    mog2_var_threshold: float = 16
    knn_dist2_threshold: float = 400
    # Improved counting rule (off by default = baseline). If a crossing happens
    # within dedup_seconds of an earlier crossing AND within dedup_px of it along
    # the line, it is treated as the same vehicle (a blob that split in two).
    dedup_seconds: float = 0.0
    dedup_px: int = 50


@dataclass
class ClipConfig:
    """Where to count in one clip. Positions are fractions of width/height."""
    name: str
    path: str
    orientation: str = "horizontal"   # "horizontal" line -> vehicles move up/down
    line_position: float = 0.5
    roi: tuple = (0.0, 0.0, 1.0, 1.0)  # x0, y0, x1, y1
    reference_count: int | None = None
    reference_events: list = field(default_factory=list)
    notes: str = ""

    @classmethod
    def from_dict(cls, d, base_dir="."):
        import os
        d = dict(d)
        d["path"] = os.path.join(base_dir, d["path"])
        d["roi"] = tuple(d.get("roi", (0, 0, 1, 1)))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------- steps 3-4
class FrameDifferencing:
    """Moving pixels = |frame_t - frame_(t-1)| > threshold."""
    def __init__(self, s: Settings):
        self.s, self.prev = s, None

    def apply(self, gray):
        if self.prev is None:
            self.prev = gray
        diff = cv2.absdiff(gray, self.prev)
        self.prev = gray
        return cv2.threshold(diff, self.s.diff_thresh, 255, cv2.THRESH_BINARY)[1]


class RunningAverage:
    """Background = exponential running average of past frames."""
    def __init__(self, s: Settings):
        self.s, self.avg = s, None

    def apply(self, gray):
        if self.avg is None:
            self.avg = gray.astype(np.float32)
        cv2.accumulateWeighted(gray, self.avg, self.s.run_avg_alpha)
        diff = cv2.absdiff(gray, cv2.convertScaleAbs(self.avg))
        return cv2.threshold(diff, self.s.diff_thresh, 255, cv2.THRESH_BINARY)[1]


class OpenCVSubtractor:
    """MOG2 / KNN. Shadows are marked 127; thresholding at 200 drops them."""
    def __init__(self, kind: str, s: Settings):
        if kind == "MOG2":
            self.m = cv2.createBackgroundSubtractorMOG2(
                history=500, varThreshold=s.mog2_var_threshold, detectShadows=True)
        else:
            self.m = cv2.createBackgroundSubtractorKNN(
                history=500, dist2Threshold=s.knn_dist2_threshold, detectShadows=True)

    def apply(self, gray):
        return cv2.threshold(self.m.apply(gray), 200, 255, cv2.THRESH_BINARY)[1]


def make_subtractor(method: str, s: Settings):
    if method == "Frame differencing":
        return FrameDifferencing(s)
    if method == "Running average":
        return RunningAverage(s)
    if method in ("MOG2", "KNN"):
        return OpenCVSubtractor(method, s)
    raise ValueError(f"Unknown method {method!r}. Choose from {METHODS}")


# ---------------------------------------------------------------- helpers
def resize(frame, width):
    h, w = frame.shape[:2]
    if w == width:
        return frame
    return cv2.resize(frame, (width, int(round(h * width / w))))


def roi_pixels(roi, shape):
    h, w = shape[:2]
    x0, y0, x1, y1 = roi
    return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)


def line_pixels(clip: ClipConfig, shape):
    """Line as a pixel coordinate plus its two end points (clipped to the ROI)."""
    h, w = shape[:2]
    x0, y0, x1, y1 = roi_pixels(clip.roi, shape)
    if clip.orientation == "horizontal":
        v = int(clip.line_position * h)
        return v, (x0, v), (x1, v)
    v = int(clip.line_position * w)
    return v, (v, y0), (v, y1)


# ---------------------------------------------------------------- steps 2-6
def detect_vehicles(frame, subtractor, s: Settings, roi_mask=None):
    """Returns (boxes, blurred, raw_mask, clean_mask). box = (x, y, w, h, (cx, cy))."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (s.blur_size, s.blur_size), 0)
    raw = subtractor.apply(blurred)
    if roi_mask is not None:
        raw = cv2.bitwise_and(raw, roi_mask)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s.morph_size, s.morph_size))
    clean = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, k, iterations=2)
    clean = cv2.dilate(clean, k, iterations=2)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        if cv2.contourArea(c) < s.min_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        boxes.append((x, y, w, h, (x + w // 2, y + h // 2)))
    return boxes, blurred, raw, clean


# ---------------------------------------------------------------- steps 7-8
class CentroidTracker:
    """Greedy nearest-neighbour tracker that counts line crossings once per track."""

    def __init__(self, line_v, orientation, s: Settings, fps: float = 25.0):
        self.line_v, self.orientation, self.s = line_v, orientation, s
        self.dedup_frames = int(round(s.dedup_seconds * fps))
        self.suppressed = 0
        self.tracks = {}
        self.next_id = 0
        self.count = 0
        self.by_direction = {"down/right": 0, "up/left": 0}
        self.events = []   # (frame_index, track_id, direction, position_along_line)

    def side(self, c):
        v = c[1] if self.orientation == "horizontal" else c[0]
        return v >= self.line_v

    def is_duplicate(self, frame_idx, pos):
        if self.dedup_frames <= 0:
            return False
        for f, _, _, p in reversed(self.events):
            if frame_idx - f > self.dedup_frames:
                break
            if abs(p - pos) <= self.s.dedup_px:
                return True
        return False

    def update(self, centres, frame_idx=0, counting=True):
        pairs = []
        for tid, t in self.tracks.items():
            for j, c in enumerate(centres):
                d = float(np.hypot(t["c"][0] - c[0], t["c"][1] - c[1]))
                if d <= self.s.max_distance:
                    pairs.append((d, tid, j))
        pairs.sort()
        used_t, used_c = set(), set()
        for _, tid, j in pairs:
            if tid in used_t or j in used_c:
                continue
            used_t.add(tid)
            used_c.add(j)
            t = self.tracks[tid]
            old, new = t["c"], centres[j]
            if counting and not t["counted"] and self.side(old) != self.side(new):
                t["counted"] = True
                pos = new[0] if self.orientation == "horizontal" else new[1]
                if self.is_duplicate(frame_idx, pos):
                    self.suppressed += 1
                else:
                    self.count += 1
                    direction = "down/right" if self.side(new) else "up/left"
                    self.by_direction[direction] += 1
                    self.events.append((frame_idx, tid, direction, pos))
            t["c"], t["missing"] = new, 0
        for tid in list(self.tracks):
            if tid not in used_t:
                self.tracks[tid]["missing"] += 1
                if self.tracks[tid]["missing"] > self.s.max_missing:
                    del self.tracks[tid]
        for j, c in enumerate(centres):
            if j not in used_c:
                self.tracks[self.next_id] = {"c": c, "missing": 0, "counted": False}
                self.next_id += 1


# ---------------------------------------------------------------- full run
def draw_overlay(frame, clip, boxes, tracker, method, line_pts):
    out = frame.copy()
    x0, y0, x1, y1 = roi_pixels(clip.roi, out.shape)
    cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (255, 200, 0), 1)
    cv2.line(out, line_pts[0], line_pts[1], (0, 0, 255), 2)
    for x, y, w, h, c in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(out, c, 3, (0, 0, 255), -1)
    cv2.putText(out, f"{method}: {tracker.count}", (8, out.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return out


def count_vehicles(clip: ClipConfig, method: str, s: Settings | None = None,
                   save_video: str | None = None, max_frames: int | None = None):
    """Run the whole pipeline on one clip. Returns a dict with count and speed."""
    s = s or Settings()
    cv2.setRNGSeed(0)   # KNN uses OpenCV's random generator; fix it so runs repeat exactly
    cap = cv2.VideoCapture(clip.path)
    if not cap.isOpened():
        raise FileNotFoundError(clip.path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    sub = make_subtractor(method, s)
    tracker = writer = roi_mask = line_pts = None
    n, t_proc = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        t0 = time.perf_counter()
        frame = resize(frame, s.resize_width)
        if tracker is None:
            v, p0, p1 = line_pixels(clip, frame.shape)
            line_pts = (p0, p1)
            tracker = CentroidTracker(v, clip.orientation, s, src_fps)
            roi_mask = np.zeros(frame.shape[:2], np.uint8)
            x0, y0, x1, y1 = roi_pixels(clip.roi, frame.shape)
            roi_mask[y0:y1, x0:x1] = 255
        boxes, *_ = detect_vehicles(frame, sub, s, roi_mask)
        tracker.update([b[4] for b in boxes], n, counting=n >= s.warmup_frames)
        t_proc += time.perf_counter() - t0
        if save_video:
            out = draw_overlay(frame, clip, boxes, tracker, method, line_pts)
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"),
                                         src_fps, (w, h))
            writer.write(out)
        n += 1
    cap.release()
    if writer:
        writer.release()
    return {
        "clip": clip.name, "method": method,
        "count": tracker.count if tracker else 0,
        "by_direction": dict(tracker.by_direction) if tracker else {},
        "events": list(tracker.events) if tracker else [],
        "suppressed": tracker.suppressed if tracker else 0,
        "frames": n,
        "fps": n / t_proc if t_proc > 0 else 0.0,
    }

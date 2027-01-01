"""Side-by-side comparison videos and README GIFs.

For each clip, all four methods run at the same time and are shown in a 2x2
grid, each tile with its boxes, the counting line and a live count against
the reference. Uses the duplicate-crossing rule (the main configuration).

    python scripts/make_videos.py        # results/demo/compare_<clip>.mp4 + results/gifs/*.gif

Needs ffmpeg on the PATH.
"""
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate import load_clips  # noqa: E402
from vehicle_counter import METHODS, Settings, CentroidTracker, detect_vehicles, make_subtractor  # noqa: E402
from vehicle_counter.pipeline import line_pixels, resize, roi_pixels  # noqa: E402

DEMO = os.path.join(ROOT, "results", "demo")
GIFS = os.path.join(ROOT, "results", "gifs")
TILE_W = 480
SETTINGS = Settings(dedup_seconds=0.25, dedup_px=50)
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Runner:
    """One method running frame by frame on one clip."""

    def __init__(self, clip, method, fps):
        self.clip, self.method = clip, method
        self.sub = make_subtractor(method, SETTINGS)
        self.fps = fps
        self.tracker = None
        self.flash = 0

    def step(self, frame, n):
        if self.tracker is None:
            v, p0, p1 = line_pixels(self.clip, frame.shape)
            self.line = (p0, p1)
            self.tracker = CentroidTracker(v, self.clip.orientation, SETTINGS, self.fps)
            self.mask = np.zeros(frame.shape[:2], np.uint8)
            x0, y0, x1, y1 = roi_pixels(self.clip.roi, frame.shape)
            self.mask[y0:y1, x0:x1] = 255
        before = self.tracker.count
        boxes, *_ = detect_vehicles(frame, self.sub, SETTINGS, self.mask)
        self.tracker.update([b[4] for b in boxes], n, counting=n >= SETTINGS.warmup_frames)
        if self.tracker.count > before:
            self.flash = int(self.fps * 0.3)
        return self.draw(frame, boxes)

    def draw(self, frame, boxes):
        out = frame.copy()
        line_col = (0, 255, 255) if self.flash > 0 else (0, 0, 255)
        self.flash = max(0, self.flash - 1)
        cv2.line(out, self.line[0], self.line[1], line_col, 3, cv2.LINE_AA)
        for x, y, w, h, c in boxes:
            cv2.rectangle(out, (x, y), (x + w, y + h), (80, 220, 80), 2, cv2.LINE_AA)
            cv2.circle(out, c, 4, (0, 0, 255), -1, cv2.LINE_AA)
        out = resize(out, TILE_W)
        ref = self.clip.reference_count
        label = f"{self.method}"
        count = f"{self.tracker.count} / {ref}"
        cv2.rectangle(out, (0, 0), (out.shape[1], 34), (25, 25, 25), -1)
        cv2.putText(out, label, (10, 24), FONT, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(count, FONT, 0.75, 2)
        cv2.putText(out, count, (out.shape[1] - tw - 10, 25), FONT, 0.75, (0, 230, 255), 2, cv2.LINE_AA)
        return out


def ffmpeg_writer(path, w, h, fps):
    return subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
         "-crf", "26", "-pix_fmt", "yuv420p", path], stdin=subprocess.PIPE)


def comparison_video(clip):
    cap = cv2.VideoCapture(clip.path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cv2.setRNGSeed(0)
    runners = [Runner(clip, m, fps) for m in METHODS]
    out_path = os.path.join(DEMO, f"compare_{clip.name}.mp4")
    writer, n = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize(frame, SETTINGS.resize_width)
        tiles = [r.step(frame, n) for r in runners]
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        title = np.full((40, grid.shape[1], 3), 245, np.uint8)
        cv2.putText(title, f"{clip.name}   reference = {clip.reference_count} vehicles   "
                    f"(yellow line flash = a count)", (12, 27), FONT, 0.62, (40, 40, 40), 1, cv2.LINE_AA)
        grid = np.vstack([title, grid])
        if writer is None:
            h, w = grid.shape[:2]
            writer = ffmpeg_writer(out_path, w, h, fps)
        writer.stdin.write(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB).tobytes())
        n += 1
    cap.release()
    writer.stdin.close()
    writer.wait()
    print("saved", out_path, [r.tracker.count for r in runners])
    return out_path


def make_gif(src, dst, start, seconds, width, fps=12):
    vf = f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start), "-t", str(seconds),
                    "-i", src, "-vf", vf, dst], check=True)
    print("saved", dst, f"{os.path.getsize(dst) / 1e6:.1f} MB")


def main():
    os.makedirs(DEMO, exist_ok=True)
    os.makedirs(GIFS, exist_ok=True)
    clips = {c.name: c for c in load_clips()}
    paths = {n: comparison_video(clips[n]) for n in ["highway_a", "highway_b", "topdown_road"]}
    make_gif(paths["highway_b"], os.path.join(GIFS, "compare_highway_b.gif"), 20.0, 8, 720)
    make_gif(paths["topdown_road"], os.path.join(GIFS, "compare_topdown_road.gif"), 1.5, 9, 720)


if __name__ == "__main__":
    main()

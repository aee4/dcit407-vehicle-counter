"""Download the public test clips into data/ and generate the practice video.

    python scripts/download_data.py
"""
import json
import os
import sys
import urllib.request

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def make_practice_video(path, seconds=12, fps=25, w=640, h=360):
    """Grey road with 8 boxes crossing the middle row. True count = 8."""
    rng = np.random.default_rng(0)
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cars = [(10, 120, 6, 1), (40, 260, 5, 1), (70, 400, 7, -1), (110, 520, 6, -1),
            (150, 120, 8, 1), (190, 400, 5, -1), (220, 260, 7, 1), (240, 520, 6, 1)]
    for f in range(seconds * fps):
        frame = np.full((h, w, 3), 90, np.uint8)
        cv2.line(frame, (w // 2, 0), (w // 2, h), (200, 200, 200), 2)
        for start, x, speed, d in cars:
            t = f - start
            if t < 0:
                continue
            y = -60 + speed * t if d == 1 else h + 60 - speed * t
            colour = (30, 30, 30) if d == 1 else (230, 230, 230)
            cv2.rectangle(frame, (x - 25, int(y) - 35), (x + 25, int(y) + 35), colour, -1)
        frame = np.clip(frame + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
        out.write(frame)
    out.release()


def main():
    os.makedirs(DATA, exist_ok=True)
    clips = json.load(open(os.path.join(ROOT, "configs", "clips.json")))["clips"]
    for c in clips:
        dest = os.path.join(DATA, c["path"])
        if os.path.exists(dest):
            print("exists  ", dest)
            continue
        if c["source"].startswith("http"):
            print("download", c["source"])
            urllib.request.urlretrieve(c["source"], dest)
            if not cv2.VideoCapture(dest).isOpened():
                os.remove(dest)
                raise RuntimeError(f"Downloaded file is not a video: {c['source']}")
        else:
            print("generate", dest)
            make_practice_video(dest)
    print("done")


if __name__ == "__main__":
    sys.exit(main())

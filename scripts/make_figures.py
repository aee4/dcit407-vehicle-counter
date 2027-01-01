"""Make the figures used in the report (results/figures/*.png).

Run scripts/evaluate.py and scripts/sweep.py first.

    python scripts/make_figures.py
"""
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate import load_clips  # noqa: E402
from vehicle_counter import METHODS, Settings, detect_vehicles, make_subtractor  # noqa: E402
from vehicle_counter.pipeline import line_pixels, resize, roi_pixels  # noqa: E402

FIG = os.path.join(ROOT, "results", "figures")
RES = os.path.join(ROOT, "results")

# colours (validated categorical slots 1-4, text inks, neutral for "baseline")
C_METHOD = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
C_BASE, C_IMPROVED = "#b4b4b4", "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "figure.dpi": 150,
})


def clips_by_name():
    return {c.name: c for c in load_clips()}


def run_to_frame(clip, method, frame_no, s=None):
    """Run the detector up to frame_no and return everything about that frame."""
    s = s or Settings()
    cv2.setRNGSeed(0)
    cap = cv2.VideoCapture(clip.path)
    sub = make_subtractor(method, s)
    roi_mask = None
    for i in range(frame_no + 1):
        ok, frame = cap.read()
        if not ok:
            break
        frame = resize(frame, s.resize_width)
        if roi_mask is None:
            roi_mask = np.zeros(frame.shape[:2], np.uint8)
            x0, y0, x1, y1 = roi_pixels(clip.roi, frame.shape)
            roi_mask[y0:y1, x0:x1] = 255
        boxes, blurred, raw, clean = detect_vehicles(frame, sub, s, roi_mask)
    cap.release()
    return frame, boxes, blurred, raw, clean


def draw(frame, clip, boxes=()):
    out = frame.copy()
    x0, y0, x1, y1 = roi_pixels(clip.roi, out.shape)
    if (x0, y0, x1, y1) != (0, 0, out.shape[1], out.shape[0]):
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), (255, 200, 0), 2)
    _, p0, p1 = line_pixels(clip, out.shape)
    cv2.line(out, p0, p1, (0, 0, 255), 3)
    for x, y, w, h, c in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(out, c, 4, (0, 0, 255), -1)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ figures
def fig_clips(cl):
    names = ["highway_a", "highway_b", "topdown_road", "practice"]
    frames = {"highway_a": 455, "highway_b": 1505, "topdown_road": 128, "practice": 100}
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for a, n in zip(ax, names):
        c = cl[n]
        f, *_ = run_to_frame(c, "MOG2", frames[n])
        a.imshow(draw(f, c))
        a.set_title(f"{n}  (reference = {c.reference_count})")
        a.axis("off")
    fig.suptitle("Test clips. Red = counting line, cyan box = region of interest",
                 color=INK2, y=0.02)
    save(fig, "clips.png")


def fig_pipeline(cl):
    c = cl["highway_b"]
    f, boxes, blurred, raw, clean = run_to_frame(c, "MOG2", 1505)
    imgs = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB), blurred, raw, clean, draw(f, c, boxes)]
    titles = ["1. Frame", "2. Grayscale + blur", "3-4. MOG2 mask (thresholded)",
              "5. After morphology", f"6-8. Vehicles ({len(boxes)}) + line"]
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.2))
    for a, im, t in zip(ax, imgs, titles):
        a.imshow(im, cmap="gray")
        a.set_title(t, fontsize=10)
        a.axis("off")
    save(fig, "pipeline_steps.png")


def fig_method_masks(cl):
    c = cl["highway_b"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for a, m in zip(ax, METHODS):
        _, boxes, _, raw, _ = run_to_frame(c, m, 1505)
        a.imshow(raw, cmap="gray")
        a.set_title(f"{m}: {len(boxes)} blobs", fontsize=10)
        a.axis("off")
    fig.suptitle("Same frame (highway_b, frame 1505), raw foreground mask from each method",
                 color=INK2, y=0.02)
    save(fig, "method_masks.png")


def linescan(clip, s=None):
    s = s or Settings()
    cap = cv2.VideoCapture(clip.path)
    rows = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fr = resize(fr, s.resize_width)
        v, p0, p1 = line_pixels(clip, fr.shape)
        rows.append(fr[v, p0[0]:p1[0]] if clip.orientation == "horizontal"
                    else fr[p0[1]:p1[1], v])
    cap.release()
    return cv2.cvtColor(np.array(rows), cv2.COLOR_BGR2RGB)


def fig_linescan(cl):
    c = cl["highway_a"]
    img = linescan(c)
    fig, ax = plt.subplots(figsize=(5.5, 8))
    ax.imshow(img, aspect=0.45)
    for t in c.reference_events:
        ax.plot([-12, -2], [t, t], color="#ec4647", lw=2, clip_on=False)
    ax.set_xlim(-14, img.shape[1])
    ax.set_ylabel("frame number")
    ax.set_xticks([])
    ax.set_title("How the reference count was made (highway_a)", loc="left")
    ax.set_xlabel("Each row = the pixels under the counting line in one frame.\n"
                  "Every vehicle that crosses leaves one streak.\n"
                  "Red ticks = the 22 counted crossings.", fontsize=8.5, color=INK2, loc="left")
    save(fig, "reference_linescan.png")


def fig_failures(cl):
    cases = [
        ("topdown_road", "MOG2", 139, "Split: one car becomes two blobs\n(both tracks cross, counted twice)"),
        ("highway_a", "MOG2", 470, "Merge: cars in neighbouring lanes\njoin into one blob (counted once)"),
        ("highway_b", "Frame differencing", 1350, "Frame differencing at 60 fps:\nonly edges move, car breaks up"),
        ("highway_a", "Running average", 212, "Non-vehicle: pedestrian on the\nhard shoulder is detected as a blob"),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(17, 6.2))
    fig.subplots_adjust(wspace=0.12, hspace=0.25)
    for j, (n, m, fno, title) in enumerate(cases):
        c = cl[n]
        f, boxes, _, _, clean = run_to_frame(c, m, fno)
        ax[0, j].imshow(draw(f, c, boxes))
        ax[0, j].set_title(title, fontsize=9.5)
        ax[1, j].imshow(clean, cmap="gray")
        ax[1, j].set_title(f"cleaned mask ({n}, {m}, frame {fno})", fontsize=7.5, color=INK2)
        for a in ax[:, j]:
            a.axis("off")
    save(fig, "failure_cases.png")


def fig_f1(summary):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(METHODS))
    w = 0.36
    for k, (v, col) in enumerate([("baseline", C_BASE), ("duplicate rule", C_IMPROVED)]):
        vals = [summary[(summary.variant == v) & (summary.method == m)].f1.iloc[0] for m in METHODS]
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=col, label=v, zorder=3)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, METHODS)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (pooled over 3 real clips)")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Event-level F1 by method", loc="left")
    save(fig, "f1_by_method.png")


def fig_counts(df):
    d = df[(df.variant == "duplicate rule") & (df["clip"] != "practice")]
    clips = ["highway_a", "highway_b", "topdown_road"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(clips))
    w = 0.19
    for k, m in enumerate(METHODS):
        vals = [d[(d["clip"] == c) & (d.method == m)].predicted.iloc[0] for c in clips]
        ax.bar(x + (k - 1.5) * (w + 0.01), vals, w, color=C_METHOD[m], label=m, zorder=3)
    for i, c in enumerate(clips):
        ref = d[d["clip"] == c].reference.iloc[0]
        ax.plot([i - 0.45, i + 0.45], [ref, ref], color=INK, lw=1.6, zorder=4)
    refs = [d[d["clip"] == c].reference.iloc[0] for c in clips]
    ax.set_xticks(x, [f"{c}\n(reference {r})" for c, r in zip(clips, refs)])
    ax.plot([], [], color=INK, lw=1.6, label="reference count")
    ax.set_xlim(-0.6, len(clips) - 0.4)
    ax.set_ylabel("vehicles counted")
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.13), fontsize=9)
    ax.set_title("Predicted vs reference count (with duplicate rule)", loc="left", pad=26)
    save(fig, "counts_by_clip.png")


def fig_speed(summary):
    s = summary[summary.variant == "duplicate rule"].set_index("method").reindex(METHODS)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    y = np.arange(len(METHODS))[::-1]
    ax.barh(y, s.mean_fps, 0.55, color="#257de0", zorder=3)
    for yi, v in zip(y, s.mean_fps):
        ax.text(v + 10, yi, f"{v} fps", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, METHODS)
    ax.set_xlabel("frames per second at 640 px width (processing only, one CPU core)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_xlim(0, s.mean_fps.max() * 1.18)
    ax.set_title("Processing speed", loc="left")
    save(fig, "speed.png")


def fig_sweep():
    p = os.path.join(RES, "sweep.csv")
    if not os.path.exists(p):
        return
    sw = pd.read_csv(p)
    areas = sorted(sw.min_area.unique())
    ks = sorted(sw.morph_size.unique())
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    fig.subplots_adjust(wspace=0.3)
    for a, m in zip(ax, METHODS):
        g = sw[sw.method == m].pivot(index="min_area", columns="morph_size", values="f1")
        g = g.reindex(index=areas, columns=ks)
        a.imshow(g.values, cmap="Blues", vmin=0.6, vmax=1.0)
        for i in range(len(areas)):
            for j in range(len(ks)):
                v = g.values[i, j]
                a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                       color="white" if v > 0.85 else INK)
        a.set_xticks(range(len(ks)), ks)
        a.set_yticks(range(len(areas)), areas)
        a.set_xlabel("morph_size")
        a.set_ylabel("min_area")
        a.set_title(m, fontsize=10)
        a.add_patch(plt.Rectangle((ks.index(5) - 0.5, areas.index(800) - 0.5), 1, 1,
                                  fill=False, ec="#ec4647", lw=2))
    fig.suptitle("F1 for each setting (duplicate rule). Red box = default used in the main results",
                 color=INK2, y=-0.06)
    save(fig, "sensitivity.png")


def main():
    os.makedirs(FIG, exist_ok=True)
    cl = clips_by_name()
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    summary = pd.read_csv(os.path.join(RES, "summary.csv"))
    fig_clips(cl)
    fig_pipeline(cl)
    fig_method_masks(cl)
    fig_linescan(cl)
    fig_failures(cl)
    fig_f1(summary)
    fig_counts(df)
    fig_speed(summary)
    fig_sweep()


if __name__ == "__main__":
    main()

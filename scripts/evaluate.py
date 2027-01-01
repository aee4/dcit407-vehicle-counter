"""Run all four background-subtraction methods on every clip and compare with
the reference counts.

Two variants of the counter are evaluated:
  baseline        - count every track that crosses the line
  duplicate rule  - ignore a crossing that happens within 0.25 s and 50 px of an
                    earlier one (one vehicle whose blob split in two)

    python scripts/evaluate.py            # results/*.csv, results/summary.md
    python scripts/evaluate.py --videos   # also save annotated videos (results/videos/)
"""
import argparse
import json
import os
import sys

import cv2
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vehicle_counter import METHODS, ClipConfig, Settings, count_vehicles  # noqa: E402
from vehicle_counter.metrics import match_events, prf  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
TOLERANCE_SECONDS = 0.5   # a predicted crossing must be this close to a reference one

VARIANTS = {
    "baseline": Settings(),
    "duplicate rule": Settings(dedup_seconds=0.25, dedup_px=50),
}


def load_clips():
    cfg = json.load(open(os.path.join(ROOT, "configs", "clips.json")))
    return [ClipConfig.from_dict(c, os.path.join(ROOT, "data")) for c in cfg["clips"]]


def clip_fps(clip):
    cap = cv2.VideoCapture(clip.path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    return fps


def evaluate(clips, variants=VARIANTS, videos=False, verbose=True):
    rows = []
    for vname, settings in variants.items():
        for clip in clips:
            tol = int(round(TOLERANCE_SECONDS * clip_fps(clip)))
            for m in METHODS:
                out = None
                if videos:
                    os.makedirs(os.path.join(RESULTS, "videos"), exist_ok=True)
                    tag = "baseline" if vname == "baseline" else "dedup"
                    out = os.path.join(RESULTS, "videos",
                                       f"{clip.name}_{m.replace(' ', '_')}_{tag}.mp4")
                r = count_vehicles(clip, m, settings, save_video=out)
                ref = clip.reference_count
                err = abs(r["count"] - ref) / ref
                tp, fp, fn = match_events([e[0] for e in r["events"]],
                                          clip.reference_events, tol)
                p, rc, f1 = prf(tp, fp, fn)
                rows.append({
                    "variant": vname, "clip": clip.name, "method": m,
                    "reference": ref, "predicted": r["count"],
                    "signed_error": r["count"] - ref,
                    "error_pct": round(100 * err, 1),
                    "accuracy_pct": round(100 * max(0.0, 1 - err), 1),
                    "tp": tp, "fp": fp, "fn": fn,
                    "precision": round(p, 3), "recall": round(rc, 3), "f1": round(f1, 3),
                    "suppressed": r["suppressed"],
                    "fps": round(r["fps"], 1), "frames": r["frames"],
                })
                if verbose:
                    print(f"{vname:15s} {clip.name:13s} {m:18s} ref={ref:3d} "
                          f"pred={r['count']:3d} acc={rows[-1]['accuracy_pct']:5.1f}% "
                          f"F1={f1:.2f} {r['fps']:.0f} fps")
    return pd.DataFrame(rows)


def summarise(df):
    """Averages over the real clips (the synthetic practice clip is excluded)."""
    real = df[df["clip"] != "practice"]
    out = []
    for (v, m), g in real.groupby(["variant", "method"], sort=False):
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        p, r, f1 = prf(tp, fp, fn)
        out.append({"variant": v, "method": m,
                    "mean_accuracy_pct": round(g.accuracy_pct.mean(), 1),
                    "total_abs_error": int(g.signed_error.abs().sum()),
                    "predicted": int(g.predicted.sum()), "reference": int(g.reference.sum()),
                    "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3),
                    "mean_fps": int(round(g.fps.mean()))})
    return pd.DataFrame(out)


def to_markdown(df, summary):
    L = ["# Results", "",
         "Count accuracy = 1 - |predicted - reference| / reference (per clip). "
         "Precision / recall / F1 come from matching each predicted crossing to a "
         f"reference crossing within {TOLERANCE_SECONDS} s. Summary rows pool the three "
         "real clips; the synthetic practice clip is only a sanity check.", ""]
    for v in summary.variant.unique():
        L += [f"## Summary: {v}", "",
              "| Method | Mean count accuracy | Abs. error | Predicted / ref | Precision | Recall | F1 | FPS |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in summary[summary.variant == v].iterrows():
            L.append(f"| {r.method} | {r.mean_accuracy_pct:.1f}% | {r.total_abs_error} | "
                     f"{r.predicted} / {r.reference} | {r.precision:.2f} | {r.recall:.2f} | "
                     f"{r.f1:.2f} | {r.mean_fps} |")
        L.append("")
    L += ["## Per clip", "",
          "| Variant | Clip | Method | Ref | Pred | Error | Accuracy | TP | FP | FN | F1 | FPS |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        L.append(f"| {r['variant']} | {r['clip']} | {r['method']} | {r['reference']} | "
                 f"{r['predicted']} | {r['signed_error']:+d} | {r['accuracy_pct']:.1f}% | "
                 f"{r['tp']} | {r['fp']} | {r['fn']} | {r['f1']:.2f} | {r['fps']:.0f} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", action="store_true", help="save annotated videos")
    a = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    df = evaluate(load_clips(), videos=a.videos)
    summary = summarise(df)
    df.to_csv(os.path.join(RESULTS, "results.csv"), index=False)
    summary.to_csv(os.path.join(RESULTS, "summary.csv"), index=False)
    with open(os.path.join(RESULTS, "summary.md"), "w") as f:
        f.write(to_markdown(df, summary))
    print()
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

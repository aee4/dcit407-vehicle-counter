"""Sensitivity sweep: how much do min_area and morph_size matter?

Runs the duplicate-rule counter for a grid of settings and stores pooled F1
and mean count accuracy per method. NOTE: the grid is evaluated on the same
clips as the main results, so the best cell is an optimistic (tuned) number.

    python scripts/sweep.py      # -> results/sweep.csv
"""
import os
import sys
from itertools import product

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate import load_clips, evaluate, summarise, RESULTS  # noqa: E402
from vehicle_counter import Settings  # noqa: E402

MIN_AREAS = [400, 800, 1600]
MORPH_SIZES = [3, 5, 9]


def main():
    clips = [c for c in load_clips() if c.name != "practice"]
    rows = []
    for a, k in product(MIN_AREAS, MORPH_SIZES):
        s = Settings(min_area=a, morph_size=k, dedup_seconds=0.25, dedup_px=50)
        df = evaluate(clips, {"sweep": s}, verbose=False)
        summ = summarise(df)
        for _, r in summ.iterrows():
            rows.append({"min_area": a, "morph_size": k, "method": r.method,
                         "f1": r.f1, "mean_accuracy_pct": r.mean_accuracy_pct})
        print(f"min_area={a:5d} morph={k}  " +
              "  ".join(f"{r.method[:8]} F1={r.f1:.2f}" for _, r in summ.iterrows()))
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "sweep.csv"), index=False)


if __name__ == "__main__":
    main()

# Vehicle Counter for a Junction (DCIT 407, Group 15)

Counts vehicles crossing a virtual line in traffic video using **classical image processing only**: background subtraction, thresholding, morphology, contours and centroid tracking. Four background subtraction methods are compared against hand-made reference counts.

University of Ghana, DCIT 407 Image Processing, Semester 1 2026/27, Topic 15.

![All four methods running side by side on highway_b](results/gifs/compare_highway_b.gif)

*All four methods running at once on one clip. Each tile shows its boxes, the counting line (it flashes yellow on a count) and its live count against the hand count. Full videos: [results/demo/](results/demo/).*

![Pipeline](results/figures/pipeline_steps.png)

## Results at a glance

Three public traffic clips, 54 vehicles in total. With the duplicate-crossing rule (see the report):

| Method | Mean count accuracy | Precision | Recall | F1 | Speed (FPS) |
|---|---:|---:|---:|---:|---:|
| Frame differencing | 86.8% | 0.84 | 0.91 | 0.88 | ~710 |
| Running average | 88.3% | 0.91 | 0.76 | 0.83 | ~630 |
| MOG2 | **90.0%** | **0.92** | 0.87 | **0.90** | ~265 |
| KNN | 85.7% | 0.88 | 0.81 | 0.85 | ~280 |

The full report is in **[docs/REPORT.md](docs/REPORT.md)** and every number is in [results/summary.md](results/summary.md). Side-by-side comparison videos for every clip are in [results/demo/](results/demo/), and GIFs in [results/gifs/](results/gifs/).

## Run it in Google Colab (easiest)

1. Beginners: open [`notebooks/01_starter_walkthrough.ipynb`](notebooks/01_starter_walkthrough.ipynb) in Colab. It explains every step on a practice video and needs no downloads.
2. Full results: open [`notebooks/02_full_evaluation.ipynb`](notebooks/02_full_evaluation.ipynb) in Colab and choose **Runtime > Run all**. It clones this repo, downloads the clips and reproduces every table and figure.

To open a notebook in Colab, go to colab.research.google.com, choose **File > Open notebook > GitHub** and paste `aee4/dcit407-vehicle-counter`.

## Run it on your computer

```bash
git clone https://github.com/aee4/dcit407-vehicle-counter.git
cd dcit407-vehicle-counter
pip install -r requirements.txt
python scripts/download_data.py     # downloads the 3 clips into data/, generates the practice clip
python scripts/evaluate.py          # results/results.csv, summary.csv, summary.md
python scripts/sweep.py             # optional: settings sweep -> results/sweep.csv (~3 min)
python scripts/make_figures.py      # results/figures/*.png
python scripts/evaluate.py --videos # optional: annotated videos -> results/videos/
python scripts/make_videos.py      # optional: 2x2 comparison videos + GIFs (needs ffmpeg)
```

## Repo layout

```
vehicle_counter/      the pipeline (pipeline.py) and event matching (metrics.py)
configs/clips.json    each clip: source URL, counting line, region of interest,
                      reference count and reference crossing frames
scripts/              download_data, evaluate, sweep, make_figures, make_videos
notebooks/            01 starter walkthrough, 02 full evaluation (Colab)
results/              results tables, figures, demo videos
docs/REPORT.md        the project report
```

## Adding our own Accra clips

1. Put the clip in `data/`, for example `data/accra_madina_1.mp4`.
2. Add an entry to `configs/clips.json` with the line position, a region of interest (fractions of width/height), `reference_count`, and `reference_events`, the frame numbers where each vehicle crosses. Two people should count each clip separately and agree on the final number.
3. Run `python scripts/evaluate.py`.

## How the pipeline works

1. Resize the frame to 640 px wide, convert to grayscale, Gaussian blur.
2. Background subtraction (frame differencing / running average / MOG2 / KNN), then threshold.
3. Keep only the region of interest. Morphological opening, closing and dilation.
4. Find contours and keep blobs of at least 800 px².
5. Track the centroids (nearest neighbour within 60 px).
6. Count a track once when its centroid crosses the line.
7. Optional duplicate rule: ignore a crossing within 0.25 s and 50 px of an earlier one (one vehicle whose blob split in two).

## Data and credits

The test clips come from [BGSLibrary](https://github.com/andrewssobral/bgslibrary) (A. Sobral, MIT licence) and are downloaded by `scripts/download_data.py`; they are not stored in this repo. The reference counts were made by us by visual inspection (method in the report). Built with OpenCV, NumPy, pandas and Matplotlib.

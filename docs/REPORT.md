# Vehicle Counter for a Junction Using Classical Image Processing

**DCIT 407: Image Processing, Semester 1, 2026/27. Group 15, Topic 15.**

## Summary

We built a program that counts the vehicles crossing a virtual line in traffic video, using only classical image processing: background subtraction, thresholding, morphology, contour analysis and centroid tracking. We compared four background subtraction methods (frame differencing, running average, MOG2 and KNN) on three public traffic clips with 54 vehicles in total. Each clip was counted by hand, and every crossing was marked with the frame where it happens.

With a simple rule that stops a single vehicle being counted twice, MOG2 performs best: event-level F1 0.90 and mean count accuracy 90.0%. Frame differencing is close behind (F1 0.88, 86.8%) and runs between two and three times faster. Every method runs many times faster than real time on an ordinary CPU. The main sources of error are:

- vehicles in neighbouring lanes merging into one blob
- one vehicle splitting into two blobs
- a pedestrian moving in the counting region

## 1. Problem

Traffic counts at junctions are used to plan signal timing, roads and public transport. Counting by hand is slow and expensive. A fixed camera and a program can count continuously.

The task is: given a video from a fixed camera, report how many vehicles cross a chosen line. We were required to use classical image processing methods, to give at least one numerical result and to compare at least two methods.

## 2. Data

### 2.1 Clips

Our plan was to film 1–2 minute clips at Accra junctions. Those clips were not ready in time, so we evaluated on three public clips that are freely available in the BGSLibrary repository (Sobral, 2013). We also used one synthetic clip as a sanity check. The Accra clips can be added later by editing one configuration file (`configs/clips.json`).

| Clip | Source file | Size, frame rate, length | View | Vehicles (reference) |
|---|---|---|---|---:|
| highway_a | BGSLibrary `video02.avi` | 320×240, 25 fps, 748 frames (30 s) | Motorway from an overpass; counting the away-bound carriageway | 22 |
| highway_b | BGSLibrary `video03.avi` | 320×240, 60 fps, 1699 frames (28 s) | Two-lane road, vehicles approaching the camera | 27 |
| topdown_road | BGSLibrary `video.avi` | 640×360, 30 fps, 374 frames (12 s) | High-angle view, vehicles moving left to right | 5 |
| practice | generated | 640×360, 25 fps, 300 frames | Grey boxes on a grey road (true count known exactly) | 8 |

Figure 1 shows each clip with its counting line and region of interest.

![Clips](../results/figures/clips.png)
*Figure 1. Test clips. Red: counting line. Cyan: region of interest (ROI).*

The ROI does two jobs. On highway_a it leaves out the opposite carriageway and the on-screen timestamp, which changes every second and would otherwise look like motion. On highway_b it leaves out the barrier and the road beyond it.

### 2.2 Reference counts

To get a reliable reference, we built a *line-scan image* for each clip. Each row of the image is the strip of pixels directly under the counting line in one frame, and the rows are stacked in time order. A vehicle crossing the line leaves exactly one streak, so counting streaks counts crossings (Figure 2).

We counted the streaks, and checked every unclear case frame by frame: trucks, a lane change, and vehicles side by side. For each crossing we also recorded the approximate frame number, accurate to about ±5 frames. This made it possible to check *which* vehicles the program found, not only how many.

![Line-scan](../results/figures/reference_linescan.png)
*Figure 2. Line-scan image for highway_a. The streak at the right around frames 200–280 is a pedestrian on the hard shoulder. It is not a vehicle and is not counted.*

## 3. Method

### 3.1 Pipeline

Every frame goes through the same steps (Figure 3):

1. **Read and resize** the frame to a width of 640 px, so the settings mean the same thing on every clip.
2. **Grayscale and Gaussian blur** (5×5) to reduce sensor noise.
3. **Background subtraction:** mark the pixels that differ from the background model (four methods, Section 3.2).
4. **Threshold** the result to a binary foreground mask. Pixels outside the ROI are set to zero.
5. **Morphology:** an opening removes small specks, a closing (two passes) fills holes inside vehicles, and a dilation (two passes) joins pieces of the same vehicle. All use a 5×5 elliptical kernel.
6. **Contours:** find the outer contours and keep those with an area of at least 800 px. Each kept contour is a vehicle candidate with a bounding box and a centroid.
7. **Tracking:** match each centroid to the nearest existing track within 60 px (greedy nearest-neighbour). Unmatched centroids start new tracks. A track that is missing for more than 10 frames is dropped.
8. **Counting:** when a track's centroid moves from one side of the line to the other, count it once and record the direction. The first 30 frames are not counted while the background model settles.

![Pipeline](../results/figures/pipeline_steps.png)
*Figure 3. The pipeline on one frame of highway_b, using MOG2.*

### 3.2 Background subtraction methods compared

| Method | How it decides a pixel is moving | Threshold |
|---|---|---|
| Frame differencing | \|frame(t) − frame(t−1)\| | > 25 |
| Running average | \|frame(t) − B(t)\|, where B(t) = (1−α)·B(t−1) + α·frame(t) with α = 0.02 (`cv2.accumulateWeighted`) | > 25 |
| MOG2 | Each pixel is modelled as a mixture of Gaussians that adapts over time (Zivkovic, 2004). `varThreshold` = 16, history 500 | label 255 (shadows, labelled 127, are dropped) |
| KNN | Each pixel is compared with its recent samples; it is background if enough samples are close (Zivkovic & van der Heijden, 2006). `dist2Threshold` = 400, history 500 | label 255 (shadows dropped) |

Figure 4 shows the raw masks the four methods produce for the same frame. Frame differencing only responds where intensity *changes* between consecutive frames, so a uniformly coloured car gives mostly edges. Running average gives solid shapes but leaves a "ghost" trail behind moving vehicles. MOG2 and KNN give the cleanest shapes.

![Masks](../results/figures/method_masks.png)
*Figure 4. Raw foreground masks from the four methods on the same frame.*

### 3.3 Duplicate-crossing rule

Looking at the first results, we saw that many extra counts came in pairs only a few frames apart. In each pair, one vehicle had split into two blobs (Figure 9, first panel), and both blobs crossed the line. We added an optional rule: **a crossing that happens within 0.25 s of an earlier crossing, and within 50 px of it along the line, is treated as the same vehicle.** The threshold is in seconds, so it works the same on the 25 fps and 60 fps clips.

A real vehicle cannot cross the same spot twice in a quarter of a second, and vehicles in neighbouring lanes are usually more than 50 px apart along the line. We report the results both without the rule (baseline) and with it.

### 3.4 Implementation

Python 3 with OpenCV, NumPy, pandas and Matplotlib. The code is in the `vehicle_counter` package. `scripts/evaluate.py` reproduces all the numbers below, `scripts/sweep.py` the settings sweep, and `scripts/make_figures.py` every figure. The same default settings are used for every clip. Only the line position and the ROI are set per clip. KNN uses OpenCV's random number generator, so we fix its seed so that results repeat exactly.

## 4. Evaluation

Three measures are used:

- **Count accuracy** (the measure the project asks for): `accuracy = 1 − |predicted − reference| / reference` for each clip, floored at 0. We report the mean over the three real clips.
- **Event-level precision, recall and F1.** A count can be right by accident: three missed cars plus three false counts still adds up to the right total. So each predicted crossing is matched one-to-one with a reference crossing that happens within 0.5 s. Matched crossings are true positives (TP). Unmatched predictions are false positives (FP), for example double counts or pedestrians. Unmatched reference crossings are false negatives (FN), meaning missed vehicles. Precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 is their harmonic mean. TP, FP and FN are pooled over the three clips.
- **Speed:** frames processed per second (FPS) at 640 px width, measured on one CPU core. The time covers steps 1–8; video decoding is excluded. Absolute FPS depends on the machine; the ranking of the methods is what matters.

The synthetic practice clip is reported separately and left out of the averages.

## 5. Results

### 5.1 Main results

**Baseline (no duplicate rule)**

| Method | Mean count accuracy | Predicted / reference | Precision | Recall | F1 | FPS |
|---|---:|---:|---:|---:|---:|---:|
| Frame differencing | 55.5% | 79 / 54 | 0.63 | **0.93** | 0.75 | ~710 |
| Running average | **89.9%** | 46 / 54 | **0.89** | 0.76 | **0.82** | ~630 |
| MOG2 | 65.5% | 62 / 54 | 0.76 | 0.87 | 0.81 | ~265 |
| KNN | 64.0% | 61 / 54 | 0.72 | 0.81 | 0.77 | ~280 |

**With the duplicate-crossing rule**

| Method | Mean count accuracy | Predicted / reference | Precision | Recall | F1 | FPS |
|---|---:|---:|---:|---:|---:|---:|
| Frame differencing | 86.8% | 58 / 54 | 0.84 | **0.91** | 0.88 | ~710 |
| Running average | 88.3% | 45 / 54 | 0.91 | 0.76 | 0.83 | ~630 |
| MOG2 | **90.0%** | 51 / 54 | **0.92** | 0.87 | **0.90** | ~265 |
| KNN | 85.7% | 50 / 54 | 0.88 | 0.81 | 0.85 | ~280 |

![F1](../results/figures/f1_by_method.png)
*Figure 5. Event-level F1, baseline versus duplicate rule.*

![Counts](../results/figures/counts_by_clip.png)
*Figure 6. Predicted counts per clip with the duplicate rule. Black line: reference count.*

Per-clip results with the duplicate rule:

| Clip | Frame diff. | Running avg. | MOG2 | KNN | Reference |
|---|---:|---:|---:|---:|---:|
| highway_a | 19 | 20 | 17 | 15 | 22 |
| highway_b | 34 | 20 | 29 | 30 | 27 |
| topdown_road | 5 | 5 | 5 | 5 | 5 |
| practice (synthetic) | 6 | 8 | 8 | 8 | 8 |

The full per-clip table, including TP/FP/FN for both variants, is in `results/summary.md`.

![Speed](../results/figures/speed.png)
*Figure 7. Processing speed (with the duplicate rule).*

### 5.2 Effect of the settings

We repeated the evaluation (with the duplicate rule) for minimum area ∈ {400, 800, 1600} and morphology kernel ∈ {3, 5, 9} (Figure 8).

- MOG2 is at its default near its best (0.90), and improves to 0.93 with a larger kernel (9).
- Frame differencing reaches 0.91 with a smaller kernel and a larger minimum area (3 and 1600). With the largest kernel it drops to 0.72–0.77, because heavy dilation merges neighbouring vehicles.
- KNN reaches 0.89 with a kernel of 3.

These results come from the same clips used for testing, so the best setting in each panel is optimistic.

![Sensitivity](../results/figures/sensitivity.png)
*Figure 8. F1 for each combination of settings. Red box: default.*

## 6. Discussion

**The count alone can mislead.** In the baseline, running average has by far the best mean count accuracy (89.9%), but it misses 13 of the 54 vehicles (recall 0.76). The total still looks good because 5 false counts partly cancel the misses. The event-level check is what exposes this, and it is why F1 is our main comparison.

**Frame differencing depends on frame rate.** At 25 fps (highway_a), vehicles move far enough between frames that differencing outlines them well, and it finds 18 of the 22 crossings. At 60 fps (highway_b), vehicles move only a few pixels per frame. Only the front and back edges change, the vehicle breaks into pieces, and the baseline counts 51 instead of 27 (Figure 9, third panel). The duplicate rule removes most of these extras (34 remain). Even so, frame differencing has the best recall of all methods, because it never absorbs a moving vehicle into the background.

**MOG2 and KNN give cleaner shapes but merge neighbours.** On highway_b they are the most accurate methods once double counts are removed (29 and 30 against 27, with almost every real crossing found). On highway_a they miss 7 and 9 vehicles. That clip is busy, vehicles are small, and vehicles side by side, especially next to the truck, merge into one blob that is counted once (Figure 9, second panel).

**Running average misses following vehicles.** Its slowly updated background leaves a trail behind each vehicle (Figure 4). When vehicles follow closely, the trail joins them, which is the likely cause of the 8 missed vehicles on highway_b.

**Speed is not the limiting factor.** Even the slowest method (MOG2, about 265 FPS) is about ten times faster than real-time video. Frame differencing and running average could run on very modest hardware.

**Overall.** If one method has to be chosen, MOG2 with the duplicate rule gives the best balance: the highest F1 (0.90), the highest precision (0.92) and the highest count accuracy (90.0%), and it can label shadows. Frame differencing is a strong, much cheaper alternative for clips at about 25 fps.

![Failures](../results/figures/failure_cases.png)
*Figure 9. Typical errors. Top row: detections. Bottom row: the cleaned mask.*

## 7. Limitations

- **Small, borrowed test set.** There are only three real clips (54 vehicles), and none was filmed in Accra. Traffic in Accra has more motorbikes, tro-tros, pedestrians and stop-and-go movement. Our results should be read as a first check of the method, not a final figure.
- **The reference was made once.** The reference counts were made by visual inspection with the line-scan method, but not independently repeated by a second person.
- **Tuned on the test clips.** The duplicate rule and the settings sweep were designed after looking at errors on these same clips, so the "with rule" numbers are optimistic. A fair test needs new clips.
- **Occlusion and merging:** vehicles side by side, or one hidden behind a truck, become one blob.
- **Shadows and lighting:** long shadows join vehicles. Night-time headlights would create bright moving regions. We did not test at night.
- **Stopped vehicles:** a vehicle that stops (queues at a junction) is gradually learned into the background by MOG2, KNN and running average, and may be lost or counted twice.
- **Non-vehicles:** pedestrians and cyclists in the ROI are detected as blobs (Figure 9, fourth panel). Nothing in the method tells a person from a car except blob size.
- **Camera:** a moving or shaking camera breaks every background subtraction method.

## 8. Future work

1. Film the planned Accra clips and count each one by hand twice (two people), then re-run `scripts/evaluate.py` with no changes to the method. This is the real test.
2. Split merged blobs using their size relative to a typical vehicle at that position in the frame, or use watershed segmentation.
3. Keep a track alive through short stops by predicting its position, for example with a Kalman filter.
4. As the side baseline the course allows, compare with a small pretrained deep-learning detector (such as YOLO) on the same clips.

## References

1. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
2. Stauffer, C., & Grimson, W. E. L. (1999). Adaptive background mixture models for real-time tracking. *IEEE CVPR*.
3. Zivkovic, Z. (2004). Improved adaptive Gaussian mixture model for background subtraction. *ICPR*.
4. Zivkovic, Z., & van der Heijden, F. (2006). Efficient adaptive density estimation per image pixel for the task of background subtraction. *Pattern Recognition Letters, 27*(7), 773–780.
5. Sobral, A. (2013). BGSLibrary: An OpenCV C++ background subtraction library. *IX Workshop de Visão Computacional*. Clips from https://github.com/andrewssobral/bgslibrary (MIT licence).
6. OpenCV documentation: background subtraction (`BackgroundSubtractorMOG2`, `BackgroundSubtractorKNN`, `accumulateWeighted`). https://docs.opencv.org

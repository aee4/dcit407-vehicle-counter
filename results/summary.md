# Results

Count accuracy = 1 - |predicted - reference| / reference (per clip). Precision / recall / F1 come from matching each predicted crossing to a reference crossing within 0.5 s. Summary rows pool the three real clips; the synthetic practice clip is only a sanity check.

## Summary: baseline

| Method | Mean count accuracy | Abs. error | Predicted / ref | Precision | Recall | F1 | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frame differencing | 55.5% | 27 | 79 / 54 | 0.63 | 0.93 | 0.75 | 713 |
| Running average | 89.9% | 8 | 46 / 54 | 0.89 | 0.76 | 0.82 | 633 |
| MOG2 | 65.5% | 18 | 62 / 54 | 0.76 | 0.87 | 0.81 | 265 |
| KNN | 64.0% | 19 | 61 / 54 | 0.72 | 0.81 | 0.77 | 279 |

## Summary: duplicate rule

| Method | Mean count accuracy | Abs. error | Predicted / ref | Precision | Recall | F1 | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frame differencing | 86.8% | 10 | 58 / 54 | 0.84 | 0.91 | 0.88 | 710 |
| Running average | 88.3% | 9 | 45 / 54 | 0.91 | 0.76 | 0.83 | 630 |
| MOG2 | 90.0% | 7 | 51 / 54 | 0.92 | 0.87 | 0.90 | 266 |
| KNN | 85.7% | 10 | 50 / 54 | 0.88 | 0.81 | 0.85 | 280 |

## Per clip

| Variant | Clip | Method | Ref | Pred | Error | Accuracy | TP | FP | FN | F1 | FPS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | highway_a | Frame differencing | 22 | 21 | -1 | 95.5% | 18 | 3 | 4 | 0.84 | 560 |
| baseline | highway_a | Running average | 22 | 21 | -1 | 95.5% | 17 | 4 | 5 | 0.79 | 487 |
| baseline | highway_a | MOG2 | 22 | 17 | -5 | 77.3% | 15 | 2 | 7 | 0.77 | 206 |
| baseline | highway_a | KNN | 22 | 16 | -6 | 72.7% | 13 | 3 | 9 | 0.68 | 218 |
| baseline | highway_b | Frame differencing | 27 | 51 | +24 | 11.1% | 27 | 24 | 0 | 0.69 | 548 |
| baseline | highway_b | Running average | 27 | 20 | -7 | 74.1% | 19 | 1 | 8 | 0.81 | 496 |
| baseline | highway_b | MOG2 | 27 | 38 | +11 | 59.3% | 27 | 11 | 0 | 0.83 | 212 |
| baseline | highway_b | KNN | 27 | 38 | +11 | 59.3% | 26 | 12 | 1 | 0.80 | 218 |
| baseline | topdown_road | Frame differencing | 5 | 7 | +2 | 60.0% | 5 | 2 | 0 | 0.83 | 1031 |
| baseline | topdown_road | Running average | 5 | 5 | +0 | 100.0% | 5 | 0 | 0 | 1.00 | 918 |
| baseline | topdown_road | MOG2 | 5 | 7 | +2 | 60.0% | 5 | 2 | 0 | 0.83 | 376 |
| baseline | topdown_road | KNN | 5 | 7 | +2 | 60.0% | 5 | 2 | 0 | 0.83 | 399 |
| baseline | practice | Frame differencing | 8 | 6 | -2 | 75.0% | 3 | 3 | 5 | 0.43 | 1039 |
| baseline | practice | Running average | 8 | 8 | +0 | 100.0% | 7 | 1 | 1 | 0.88 | 899 |
| baseline | practice | MOG2 | 8 | 8 | +0 | 100.0% | 8 | 0 | 0 | 1.00 | 422 |
| baseline | practice | KNN | 8 | 8 | +0 | 100.0% | 8 | 0 | 0 | 1.00 | 388 |
| duplicate rule | highway_a | Frame differencing | 22 | 19 | -3 | 86.4% | 18 | 1 | 4 | 0.88 | 548 |
| duplicate rule | highway_a | Running average | 22 | 20 | -2 | 90.9% | 17 | 3 | 5 | 0.81 | 492 |
| duplicate rule | highway_a | MOG2 | 22 | 17 | -5 | 77.3% | 15 | 2 | 7 | 0.77 | 209 |
| duplicate rule | highway_a | KNN | 22 | 15 | -7 | 68.2% | 13 | 2 | 9 | 0.70 | 222 |
| duplicate rule | highway_b | Frame differencing | 27 | 34 | +7 | 74.1% | 26 | 8 | 1 | 0.85 | 541 |
| duplicate rule | highway_b | Running average | 27 | 20 | -7 | 74.1% | 19 | 1 | 8 | 0.81 | 487 |
| duplicate rule | highway_b | MOG2 | 27 | 29 | +2 | 92.6% | 27 | 2 | 0 | 0.96 | 213 |
| duplicate rule | highway_b | KNN | 27 | 30 | +3 | 88.9% | 26 | 4 | 1 | 0.91 | 220 |
| duplicate rule | topdown_road | Frame differencing | 5 | 5 | +0 | 100.0% | 5 | 0 | 0 | 1.00 | 1042 |
| duplicate rule | topdown_road | Running average | 5 | 5 | +0 | 100.0% | 5 | 0 | 0 | 1.00 | 911 |
| duplicate rule | topdown_road | MOG2 | 5 | 5 | +0 | 100.0% | 5 | 0 | 0 | 1.00 | 374 |
| duplicate rule | topdown_road | KNN | 5 | 5 | +0 | 100.0% | 5 | 0 | 0 | 1.00 | 398 |
| duplicate rule | practice | Frame differencing | 8 | 6 | -2 | 75.0% | 3 | 3 | 5 | 0.43 | 1052 |
| duplicate rule | practice | Running average | 8 | 8 | +0 | 100.0% | 7 | 1 | 1 | 0.88 | 900 |
| duplicate rule | practice | MOG2 | 8 | 8 | +0 | 100.0% | 8 | 0 | 0 | 1.00 | 424 |
| duplicate rule | practice | KNN | 8 | 8 | +0 | 100.0% | 8 | 0 | 0 | 1.00 | 389 |

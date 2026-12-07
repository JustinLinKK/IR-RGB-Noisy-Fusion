# Dark fruit source audit

**The capture metadata and visible-camera color and shape support the orange label.** The paired visible camera shows a round orange-colored fruit on the floor checkerboard. The full recording also shows a separate red apple behind the table. The published IR crop contains only the fruit on the floor. The v11 class and box agree with that target. The camera dataset describes the specimen as `20261205_orange`. This audit is a visual and pixel-level check by Codex. The dataset marks the box as model-assisted and records zero human reviews.

## Capture and crop

The gallery source is `video_2026-12-05_18-55-19_777616__f0000495__fruit_black_v9__context_v9`. The two raw camera videos and `frame_times.csv` are in `D:\253_dataset\video_2026-12-05_18-55-19_777616`. Both videos use zero-based file frame 495 at video time 49.5 s. The log gives visible sequence 4692 and IR sequence 4714, with a host-arrival gap of 45.13 ms. This is a paired capture of a stationary floor target. The timing metadata measures host arrival.

The visible image comes from the original bright recording. The black-RGB benchmark uses an all-zero RGB input. The saved IR retains grayscale information from the original capture. Decoding `ir_raw.avi`, applying OpenCV `COLOR_BGR2GRAY`, and cropping at `[502, 510, 224, 173]` in `[x, y, width, height]` coordinates reproduced the released IR exactly. All 38,752 pixels matched, with maximum absolute difference zero. Their raw grayscale byte SHA-256 is `571702a6b980f784db4f3ad214575faf7768b334e42218c93357673bc4a5636a`. The v11 foreground box is `[86, 63, 139, 108]` in crop-local, exclusive-maximum XYXY coordinates. The camera split assigns source group `src_2f004de59f78259ec3ae` to evaluation.

The three-panel figure compares the original visible crop, raw IR crop, and released grayscale input. Both cameras retain their original pixel values. Only panel size changes for display. The evidence file records both complete raw frame hashes, both source-video hashes, input PNG hashes, crop coordinates, timing, and detection scores. [Source figure](dark_source_evidence.png) · [Evidence ledger](source_evidence.json)

The original evidence crops are [visible-camera RGB](source_rgb_context.png) and [raw IR camera color](source_ir_color_crop.png). With OpenCV and NumPy installed, the following command regenerates both PNGs from the two camera files, checks the grayscale IR for exact equality, and prints encoded-file and decoded-pixel hashes. [Reproduction script](reproduce_source_crops.py)

```sh
python reproduce_source_crops.py --recordings /path/to/253_dataset --dataset /path/to/data/v11 --out ./reproduced
```

## What the gallery displays

The teacher panel draws the independent v11 orange annotation over the POSTECH pseudo-reference. Each method panel draws frozen YOLO predictions at confidence ≥ 0.25. The same detector also predicts apple at 0.58 when applied to the original teacher image, with IoU 0.940 against the orange box. That additional prediction is available in the frozen record.

| Noise case | Original DVN | Traditional fusion | Proposed ML |
| --- | --- | --- | --- |
| Original | No detection ≥ 0.25 | Orange 0.45 and apple 0.35 | Apple 0.70 |
| RGB noisy | No detection ≥ 0.25 | Apple 0.74 | Apple 0.82 |
| IR noisy | No detection ≥ 0.25 | Apple 0.44 and orange 0.39 | Apple 0.76 |
| Both noisy | No detection ≥ 0.25 | Apple 0.71 | Apple 0.79 |

All predictions displayed for those three methods overlap the v11 fruit with IoU between 0.920 and 0.964. The traditional detector emitted overlapping boxes bearing two candidate classes in the original and IR-noisy cases. The proposed model’s output led to a wrong-class detection in all four cases. An accurate gallery keeps the displayed boxes and the orange annotation. Per-panel captions can report “apple, wrong class,” “orange + apple, overlapping detections,” or “no detection ≥ 0.25” directly from frozen predictions. A separate ablation gallery should disclose its class restriction and source-selection rule.

## Class support

Dark means the v11 `no_light` condition. All 257 fruit images in this condition have synthetic black RGB. The following are **images / unique source groups**. Counts use `configs/camera_split.jsonl`, which groups related crops and sensor identities and assigns train, tune, evaluation, buffer, or reflection-diagnostic partitions. Four noise variants of one image count once here. Nonfruit rows have their own background role and are outside the fruit-class counts.

| Partition | Apple | Orange | Banana | All fruit |
| --- | ---: | ---: | ---: | ---: |
| Train | 15 / 7 | 0 / 0 | 70 / 35 | 85 / 42 |
| Tune | 6 / 3 | 0 / 0 | 18 / 9 | 24 / 12 |
| Evaluation | 50 / 25 | 17 / 8 | 45 / 23 | 112 / 56 |
| Buffer excluded | 4 / 2 | 0 / 0 | 13 / 7 | 17 / 9 |
| Reflection diagnostic excluded | 0 / 0 | 0 / 0 | 19 / 13 | 19 / 13 |
| Total | 75 / 37 | 17 / 8 | 165 / 87 | 257 / 132 |

Orange has the fewest dark examples. All 17 orange images fall in evaluation, from 8 groups across 2 recordings. The apple-and-banana dark fruit evaluation contains 95 positive images in 48 groups. The full and restricted fruit evaluation cohorts each contain exactly one labeled foreground target per image. A three-class reference on the original cohort preserves the dark-orange failure. Differences in aggregate scores between the full and restricted cohorts also reflect the change in class and sample composition. [Counts and group membership](dark_class_counts.json)

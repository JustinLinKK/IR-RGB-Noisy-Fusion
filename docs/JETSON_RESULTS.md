# Jetson results

The selected model completed **13.68 fusion-only FPS** and **10.98 fusion + fruit-detection FPS** on the Jetson Orin Nano Super. These are batch-one 640 × 480 paired-frame replays with 5 post-warm-up runs of at least 60 seconds per workload. The original course proposal targeted 30 FPS at this size.

| Method (repeats per workload) | Nonfruit fusion FPS | Nonfruit latency p50 / p95 (ms) | Fruit fusion + YOLO FPS | Fruit latency p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Classical guided fusion (3) | 8.16 | 259.1 / 260.6 | 5.89 | 351.4 / 355.3 |
| Original DVN (3) | 1.67 | 1199.3 / 1203.4 | 1.61 | 1238.2 / 1240.2 |
| Selected fusion model (5) | 13.68 | 144.5 / 145.1 | 10.98 | 181.3 / 182.1 |

The proposed nonfruit runs completed 4,140 frames in 302.7 s. The fruit runs completed 3,360 frames in 305.9 s. FPS pools frame counts and durations. Latency includes waiting after admission to the bounded replay pipeline. Each track uses the same frame sequence across methods.

## Where each frame spends time

| Workload | CPU decode + normalize (ms) | CPU worker finished to frame service (ms) | Fusion host span (ms) | Remaining detector + sync host span (ms) |
| --- | ---: | ---: | ---: | ---: |
| Nonfruit fusion | 29.56 | 41.39 | 72.00 | 0.17 |
| Fruit fusion + YOLO | 27.75 | 62.01 | 11.53 | 79.02 |

On fruit frames, mean CUDA-event spans were 71.00 ms for fusion including input transfer/submission, 0.47 ms for detector input preparation, 12.58 ms for frozen YOLO inference and 5.89 ms for NMS and coordinate scaling. The host span after fusion includes waiting for queued GPU work and collecting boxes. Nonfruit fusion includes collecting the CPU image. CPU decode can overlap the previous frame, so these stage means have overlapping time boundaries. [Per-repeat frame counts, FPS and latency](../results/jetson/final/repeat_summary.csv)

## Does deployment preserve the released outputs?

The selected numerical path passed its tuning tolerances before timing. On the standardized evaluation subset, deployed mAP50 changed +0.020 percentage points against release AMP with stock batch-one YOLO, and +0.091 points against FP32 fusion with the same stock detector. Nonfruit PSNR and SSIM changed -0.0005 dB and -0.000011 against release AMP. Moving detector preprocessing from CPU to GPU preserved all 96 FP16 detector inputs and all output boxes, scores and classes when using the same compiled detector.

| Geometry and comparison | mAP50 | mAP50–95 | Precision at 0.25 | Recall at 0.25 | Nonfruit PSNR (dB) | Nonfruit SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native, archived workstation mixed batch 8 | 0.7237 | 0.5728 | 0.6778 | 0.6354 | 35.382 | 0.96176 |
| Native, FP32 fusion, stock detector batch 1 | 0.7270 | 0.5744 | 0.6932 | 0.6354 | 35.385 | 0.96177 |
| Native, deployed release AMP, stock detector batch 1 | 0.7263 | 0.5753 | 0.6966 | 0.6458 | 35.382 | 0.96176 |
| Native, release AMP, stock detector batch 8 | 0.7263 | 0.5753 | 0.6966 | 0.6458 | — | — |
| 640 × 480, FP32 fusion, stock detector batch 1 | 0.7085 | 0.5504 | 0.6250 | 0.6250 | 31.846 | 0.95210 |
| 640 × 480, release AMP, stock detector batch 1 | 0.7093 | 0.5508 | 0.6250 | 0.6250 | 31.846 | 0.95209 |
| 640 × 480, release AMP, stock detector batch 8 | 0.7094 | 0.5524 | 0.6250 | 0.6250 | — | — |
| 640 × 480, compiled fusion, stock detector batch 1 | 0.7093 | 0.5529 | 0.6250 | 0.6250 | — | — |
| 640 × 480, deployed, detector batch 1 | 0.7095 | 0.5532 | 0.6250 | 0.6250 | 31.845 | 0.95208 |

The diagnostic evaluation subset has 24 fruit pairs and 9 nonfruit pairs. All four noise cases are run, giving 96 fruit and 36 nonfruit inputs. The batch-eight row uses eight copies of the same fused image to isolate batch arithmetic. The full release evaluation uses mixed eight-image chunks. Quality scores use all native labels or the same labels transformed to the standardized canvas, including ignore regions.

The archived workstation row comes from the final release's actual mixed batches of eight. All 132 normalized native RGB/NIR input pairs matched their archived SHA-256 values exactly. Across devices, 0 of 132 fused float32 images had identical whole-image hashes. Hardware, library versions and detector batch composition vary in this comparison. The native Jetson batch-one and repeated-eight rows isolate the batch effect on one board. [Native cross-device receipt](../results/jetson/cross_device_native.json)

## Throughput and scheduling

The detector-conversion study used all 180 tuning fruit pairs under all four corruption conditions. With the selected fusion checkpoint (`a071a5227522`), the stock and compiled frozen YOLO obtained mAP50 0.87797 and 0.87799, respectively. Recall at 0.25 was 0.61944 for stock inference and 0.61944 for compiled inference. Exactly 1 of 720 complete prediction lists were identical. Scores for each lighting and noise group are available in the [detector qualification receipt](../results/jetson/detector_qualification/summary.json).

The target runs the same serialized detector engine, stock class-aware NMS, square letterbox and thresholds for every fruit FPS method. The baseline run records the preceding proposed source as build context, but its only executed fusion methods are classical and original DVN.

The two paired nonfruit lookahead gains were +31.1%, +33.1%. This met the prior project criterion of at least 5% mean gain with improvement in every repeat.

On the final checkpoint, the short nonfruit scheduling control changed from 10.38 FPS serial to 13.71 FPS with CPU lookahead (+32.1%). Median admission-to-output latency changed from 96.6 to 144.4 ms. These are two shorter runs per schedule, separate from the five sustained runs.

The two paired fruit lookahead gains were +20.1%, +20.3%. This met the prior project criterion of at least 5% mean gain with improvement in every repeat.

On the final checkpoint, the short fruit scheduling control changed from 9.18 FPS serial to 11.03 FPS with CPU lookahead (+20.2%). Median admission-to-output latency changed from 109.8 to 180.8 ms. These are two shorter runs per schedule, separate from the five sustained runs.

Per-repeat FPS, per-frame stage timings, temperatures, exact source hashes and quality outputs are available in the [run receipts](../results/jetson/). The [deployment instructions](JETSON_DEPLOYMENT.md) define the timing boundaries and reproduce the measurements.

## Supplementary dark-only class experiment

[Apple/banana task, original orange audit, fresh Jetson metrics and reproduction](DARK_CLASS_ABLATION.md). This additional study leaves the primary three-class results unchanged.

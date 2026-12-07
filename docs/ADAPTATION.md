# Camera adaptation study

The user requested adaptation to collected data following the course example. This extends public pretraining with a separate blocked within-session experiment. The teacher, fruit detector, original DVN and classical parameters are frozen. No camera evaluation-block metric selects a checkpoint.

## Frozen split

1,399 training pairs (675 fruit / 724 nonfruit), 391 tuning pairs (180 / 211), and 477 evaluation pairs (262 / 215). Boundary/diagnostic exclusions: 169. Source IR sequences, source aliases, augmentation families and identical IR hashes are unioned. Each recording is split in temporal order at 60% / 80%, with five sequence counts excluded on each side of each boundary.

Original broad leakage groups and specimens overlap temporal partitions. This measures within-session adaptation; it is not a scene- or session-independent test. The complete v11 benchmark was historically examined before this new split.

## Candidate recipes

| Candidate | Updated layers | Learning rate | Camera proportion | Fruit-box loss | Extra MSE | Steps/checkpoints |
|---|---|---:|---:|---:|---:|---|
| camera_detail | detail | 5e-05 | 75% | 0.003 | 0 | 12000; [4000, 8000, 12000] |
| camera_full | all | 1e-05 | 75% | 0.003 | 0 | 12000; [4000, 8000, 12000] |
| camera_task | all | 2e-05 | 70% | 0.012 | 0 | 12000; [4000, 8000, 12000] |
| camera_fidelity | all | 2e-05 | 60% | 0.0 | 25 | 8000; [2000, 4000, 8000] |

All candidates start from the frozen public-study winner. Camera/public replay batches balance content and lighting; camera samples balance recording. Invalid support contributes no gradient, and samples with ignored secondary-fruit regions receive fidelity supervision rather than incomplete detection supervision. The detector weights and running statistics stay fixed.

## Promotion gates

```json
{
  "own_tune_map50_gain_min": 0.003,
  "own_tune_psnr_max_drop_db": 0.2,
  "own_tune_ssim_max_drop": 0.002,
  "own_tune_lighting_map50_max_drop": 0.02,
  "public_fruit_map50_max_drop": 0.01,
  "public_postech_psnr_max_drop_db": 0.5,
  "public_postech_ssim_max_drop": 0.005
}
```

Maximize camera-tune macro mAP50 among eligible checkpoints, then tune SSIM and PSNR. A bounded 25/50/75% weight interpolation with the public initializer is predeclared only if no trained candidate passes. Public retention uses the original category-balanced public quality score and six fruit lighting/noise cells; final public reporting uses all four noise cases and image-weighted quality cells.

## Measured selection evidence

| Candidate | Step | Tune mAP50 (%) | Tune PSNR | Tune SSIM | Public mAP50 (%) | Public PSNR | Eligible | Reasons |
|---|---:|---:|---:|---:|---:|---:|---|---|
| public_pretrained | 0 | 67.15 | 34.610 | 0.95505 | 43.66 | 40.628 | baseline | — |
| camera_detail | 4000 | 68.21 | 34.905 | 0.95727 | 43.86 | 40.221 | True | — |
| camera_detail | 8000 | 67.43 | 34.952 | 0.95753 | 43.71 | 40.213 | False | insufficient_camera_tune_detection_gain |
| camera_detail | 12000 | 67.97 | 34.960 | 0.95757 | 43.74 | 40.221 | True | — |
| camera_full | 4000 | 69.03 | 34.867 | 0.95839 | 43.69 | 39.696 | False | public_psnr_regression, public_ssim_regression |
| camera_full | 8000 | 69.67 | 34.745 | 0.95849 | 43.57 | 39.569 | False | public_psnr_regression, public_ssim_regression |
| camera_full | 12000 | 69.20 | 34.726 | 0.95849 | 43.67 | 39.608 | False | public_psnr_regression, public_ssim_regression |
| camera_task | 4000 | 90.83 | 33.979 | 0.95622 | 43.37 | 38.958 | False | camera_tune_psnr_regression, public_psnr_regression, public_ssim_regression |
| camera_task | 8000 | 91.73 | 33.513 | 0.95575 | 43.70 | 38.483 | False | camera_tune_psnr_regression, public_psnr_regression, public_ssim_regression |
| camera_task | 12000 | 91.17 | 33.425 | 0.95569 | 43.64 | 38.409 | False | camera_tune_psnr_regression, public_psnr_regression, public_ssim_regression |
| camera_fidelity | 2000 | 64.13 | 35.267 | 0.95822 | 43.23 | 40.412 | False | insufficient_camera_tune_detection_gain, camera_tune_poor_light_detection_regression, camera_tune_no_light_detection_regression |
| camera_fidelity | 4000 | 64.72 | 35.408 | 0.95907 | 43.96 | 40.201 | False | insufficient_camera_tune_detection_gain, camera_tune_poor_light_detection_regression |
| camera_fidelity | 8000 | 64.64 | 35.491 | 0.95924 | 43.56 | 40.321 | False | insufficient_camera_tune_detection_gain, camera_tune_poor_light_detection_regression |

Selected: **camera_detail**, step 4000. Checkpoint SHA-256: `89fa2363e6b884a2281aa47359c586b00fe0f2737afdfba632a73cf06bb908e0`.

The release contains one proposed checkpoint. Competing fusion checkpoints remain in the local research archive, while configuration, candidate scores, hashes and exact evaluation predictions are preserved.

## Reproduction and runtime

See REPRODUCE.md for public pretraining, camera-cache creation, four candidate workers and selection. The overnight run used three concurrent training jobs and a process-group deadline guard. The final authorized GPU cutoff was December 7, 2026, 09:00 America/Los_Angeles (17:00 UTC). Historical guard receipts record actual completion; portable user-launched reproduction does not inherit an expired deadline.

# Public pretraining and checkpoint study

The public study preceded camera adaptation. POSTECH and Open Images proxy training sources were separate from public validation groups. Validation was reused for model development, so its final metrics are validation results.

| Candidate | Step | Fruit macro mAP50 (%) | POSTECH PSNR | POSTECH SSIM | Eligible | Reasons |
|---|---:|---:|---:|---:|---|---|
| continuation | 2000 | 43.216 | 40.996 | 0.96873 | False | insufficient_public_detection_gain |
| continuation | 4000 | 43.152 | 41.067 | 0.96929 | False | insufficient_public_detection_gain |
| continuation | 8000 | 43.185 | 41.100 | 0.96966 | False | insufficient_public_detection_gain |
| signal_aware | 2000 | 43.515 | 40.038 | 0.96962 | False | public_psnr_regression |
| signal_aware | 4000 | 43.039 | 40.459 | 0.97068 | False | insufficient_public_detection_gain, public_psnr_regression |
| signal_aware | 8000 | 43.655 | 40.628 | 0.97106 | True | — |
| fruit_supervised | 2000 | 43.409 | 40.849 | 0.96758 | True | — |
| fruit_supervised | 4000 | 43.402 | 40.704 | 0.96797 | True | — |
| fruit_supervised | 8000 | 43.552 | 40.665 | 0.96806 | True | — |
| signal_fruit_supervised | 2000 | 44.154 | 40.162 | 0.96865 | False | public_psnr_regression |
| signal_fruit_supervised | 4000 | 43.779 | 40.237 | 0.96917 | False | public_psnr_regression |
| signal_fruit_supervised | 8000 | 44.220 | 40.251 | 0.96942 | False | public_psnr_regression |
| public_best_extended | 6000 | 43.728 | 40.614 | 0.97043 | False | public_psnr_regression |
| public_best_extended | 12000 | 43.820 | 40.602 | 0.97030 | False | public_psnr_regression |
| public_best_extended | 24000 | 43.544 | 40.625 | 0.97069 | False | public_psnr_regression |
| signal_interpolation_025 | 0 | 42.213 | 37.687 | 0.94980 | False | insufficient_public_detection_gain, public_psnr_regression, public_ssim_regression, public_black_detection_regression |
| signal_interpolation_050 | 0 | 43.799 | 38.426 | 0.96287 | False | public_psnr_regression, public_ssim_regression |
| signal_interpolation_075 | 0 | 44.322 | 39.750 | 0.96887 | False | public_psnr_regression |

Public initializer selected: **signal_aware**, step 8000.

The first AMP attempt overflowed before parameter updates. A guarded precision probe established finite updates at scale 4096; the resumed study retried overflowed batches without counting skipped optimizer steps. All repairs and failed attempts are preserved in provenance. Additional public training and parameter interpolation did not automatically qualify for promotion; original gates were retained.

Public selection quality is macro-averaged by POSTECH category/lighting/noise. Public fruit selection uses original and both-noisy cases. The final report separately runs every method on all four corruption cases with fixed batch-eight detection. Therefore final reporting averages are not interchangeable with the selection objective.

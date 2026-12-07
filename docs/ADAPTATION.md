# Camera adaptation and final quality revision

The proposed fusion architecture is fixed. The teacher, fruit detector, DVN and classical parameters remain frozen. The final refinement selects on 391 tuning pairs and public retention; the 477 evaluation-block metrics are calculated after the winner is frozen.

## Frozen split

1,399 camera training pairs (675 fruit / 724 nonfruit), 391 tuning pairs (180 / 211), and 477 evaluation pairs (262 / 215). Boundary/diagnostic exclusions: 169. Source IR sequences, aliases, augmentation families and identical IR hashes stay together. Temporal boundaries have five sequence counts excluded on each side.

The same environments and specimens can occur across partitions. This is within-session adaptation. The full benchmark was previously examined during development; this is not a fresh blind or session-independent test.

## Selected proposed method

Checkpoint: `a071a5227522628abea6c3b3c6a33c431ce5944b9f83fdbea6f5ab28b410d546`. Selection identifier: **adaptive_anchor2000_90**, step 0.

Step 0 denotes an offline weight blend; its trained ancestors and retained optimizer updates are recorded in the selected recipe. Only the selected proposed model is shipped. Read the winner-specific recipe and replay commands in [REPRODUCE.md](REPRODUCE.md). Candidate scores and hashes below are audit evidence, not alternative released methods.

The final two weight blends were added through an explicitly documented adaptive amendment after examining tuning scores. Their source checkpoint and 80%/90% fractions were fixed before their own validation. The same gates and evaluation exclusion remained in force; these two trials were not part of the original preregistered pool. See provenance/studies/quality_revision/adaptive_authorization.json.

## Selection evidence

The priority is camera-tuning detection accuracy, subject to the predeclared camera-fidelity and public-retention constraints. The final revision also protects the previously released model. No gate is weakened to obtain a promotion. The immutable plan and deadline amendment are in provenance/studies/quality_revision/.

| Candidate | Step | Tune mAP50 (%) | Tune PSNR | Tune SSIM | Public mAP50 (%) | Public PSNR | Eligible | Reasons |
|---|---:|---:|---:|---:|---:|---:|---|---|
| public_pretrained | 0 | 67.15 | 34.610 | 0.95505 | 43.66 | 40.628 | reference | — |
| camera_detail | 4000 | 68.21 | 34.905 | 0.95727 | 43.86 | 40.221 | reference | — |
| fidelity_to_task | 9000 | 89.72 | 34.609 | 0.95841 | 43.91 | 39.740 | False | public/public_psnr, release/tune_psnr |
| fidelity_to_task | 5000 | 89.48 | 34.724 | 0.95844 | 43.39 | 39.787 | False | public/public_psnr |
| public_anchor | 9000 | 89.29 | 34.407 | 0.95763 | 43.53 | 39.614 | False | public/tune_psnr, public/public_psnr, release/tune_psnr, release/public_psnr |
| public_anchor | 5000 | 89.15 | 34.611 | 0.95815 | 43.80 | 39.703 | False | public/public_psnr, release/tune_psnr, release/public_psnr |
| task_repair | 9000 | 88.83 | 33.945 | 0.95626 | 43.78 | 39.330 | False | public/tune_psnr, public/public_psnr, release/tune_psnr, release/public_psnr |
| public_anchor | 2000 | 88.22 | 34.879 | 0.95829 | 43.78 | 40.103 | False | public/public_psnr |
| task_repair | 5000 | 88.09 | 34.021 | 0.95632 | 43.55 | 39.394 | False | public/tune_psnr, public/public_psnr, release/tune_psnr, release/public_psnr |
| task_repair | 2000 | 87.10 | 34.142 | 0.95662 | 43.77 | 39.437 | False | public/tune_psnr, public/public_psnr, release/tune_psnr, release/public_psnr |
| adaptive_anchor2000_90 | 0 | 85.96 | 34.940 | 0.95811 | 43.64 | 40.256 | True | — |
| fidelity_to_task | 2000 | 85.70 | 34.931 | 0.95838 | 43.76 | 40.116 | False | public/public_psnr |
| mix_task4_public_60 | 0 | 85.35 | 34.584 | 0.95430 | 43.78 | 40.087 | False | public/public_psnr, release/tune_psnr, release/tune_ssim |
| adaptive_anchor2000_80 | 0 | 84.16 | 34.970 | 0.95786 | 43.64 | 40.373 | True | — |
| mix_task4_public_45 | 0 | 78.69 | 34.672 | 0.95391 | 43.83 | 40.265 | False | release/tune_psnr, release/tune_ssim |
| mix_task4_fidelity_45 | 0 | 74.75 | 35.053 | 0.95800 | 43.75 | 40.164 | True | — |
| mix_task4_fidelity_30 | 0 | 69.27 | 35.249 | 0.95849 | 43.72 | 40.303 | True | — |

## Timing and reproducibility

The final user deadline was December 7, 2026, 09:00 America/Los_Angeles (17:00 UTC). Later planned waves were cancelled after the deadline amendment. Scoped guards checkpoint and stop only this study. Training/selection receipts retain the actual times. Portable replay commands have no expired historical time restriction.

The public-only initialization ablation remains in RESULTS.md. Fresh scratch training reproduces the procedure rather than promising identical historical bytes; exact evaluation replay uses the supplied single proposed checkpoint.

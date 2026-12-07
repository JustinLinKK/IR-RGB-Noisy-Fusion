# Full public and collected-data results

The main collected-data table uses withheld temporal blocks. Full-v11 tables are retrospective descriptions and include camera training/tuning rows. Public results use reused public validation, not a fresh test. AP is in percent; PSNR is dB. Each row is evaluated on the same samples across methods. Fruit and nonfruit quality are separate tasks.

## Lighting averages

Each row averages the four corruption cases equally. These summaries do not replace the per-case tables. Fruit mAP50 and nonfruit quality measure different tasks.

**Results depend on lighting.** Averaged equally over the four corruption cases, poor-light camera fruit mAP50 is 83.51% for the proposed model, 30.95% for traditional fusion and 63.32% for original DVN. With synthetic black RGB, the corresponding values are 48.30%, 40.58% and 3.76%. Detection and teacher-reference image quality remain separate outcomes; all condition-level wins and regressions are retained below.

### Withheld camera blocks

| Lighting | Method | Fruit mAP50 (%) | Nonfruit PSNR (dB) | Nonfruit SSIM |
|---|---|---:|---:|---:|
| Normal | Traditional | 98.68 | 37.24 | 0.9650 |
| Normal | Original DVN | 100.00 | 20.23 | 0.7872 |
| Normal | Proposed ML | 100.00 | 34.31 | 0.9616 |
| Poor light | Traditional | 30.95 | 37.89 | 0.9670 |
| Poor light | Original DVN | 63.32 | 16.79 | 0.4907 |
| Poor light | Proposed ML | 83.51 | 35.00 | 0.9651 |
| Black RGB (synthetic) | Traditional | 40.58 | 32.60 | 0.8931 |
| Black RGB (synthetic) | Original DVN | 3.76 | 14.36 | 0.0974 |
| Black RGB (synthetic) | Proposed ML | 48.30 | 37.90 | 0.9584 |

### Public validation

| Lighting | Method | Fruit mAP50 (%) | Nonfruit PSNR (dB) | Nonfruit SSIM |
|---|---|---:|---:|---:|
| Normal | Traditional | 50.26 | 40.00 | 0.9684 |
| Normal | Original DVN | 39.12 | 25.48 | 0.7532 |
| Normal | Proposed ML | 49.52 | 40.43 | 0.9691 |
| Poor light | Traditional | 43.53 | 40.40 | 0.9675 |
| Poor light | Original DVN | 21.77 | 24.07 | 0.2735 |
| Poor light | Proposed ML | 46.28 | 40.61 | 0.9715 |
| Black RGB (synthetic) | Traditional | 25.85 | 39.27 | 0.9457 |
| Black RGB (synthetic) | Original DVN | 2.07 | 23.13 | 0.1138 |
| Black RGB (synthetic) | Proposed ML | 33.63 | 41.60 | 0.9708 |

## Withheld camera blocks — 477 pairs

### Fruit mAP50 (%)

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 100.00 | 100.00 | 100.00 | 87.50 | 81.05 |
| Normal | RGB noise | 100.00 | 100.00 | 100.00 | 99.34 | 81.05 |
| Normal | IR noise | 96.70 | 100.00 | 100.00 | 87.50 | 34.01 |
| Normal | Both noisy | 98.02 | 100.00 | 100.00 | 99.34 | 34.01 |
| Poor light | Original | 28.50 | 31.82 | 85.59 | 82.18 | 88.75 |
| Poor light | RGB noise | 34.53 | 93.92 | 90.11 | 34.65 | 88.75 |
| Poor light | IR noise | 21.16 | 40.69 | 62.71 | 82.18 | 70.68 |
| Poor light | Both noisy | 39.60 | 86.84 | 95.62 | 34.65 | 70.68 |
| Black RGB | Original | 53.07 | 4.39 | 58.14 | 3.39 | 47.17 |
| Black RGB | RGB noise | 35.92 | 3.51 | 49.10 | 5.24 | 47.17 |
| Black RGB | IR noise | 47.28 | 3.62 | 44.37 | 3.39 | 36.52 |
| Black RGB | Both noisy | 26.02 | 3.54 | 41.57 | 5.24 | 36.52 |


### Nonfruit PSNR / SSIM

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 41.92 / 0.9911 | 20.31 / 0.8005 | 35.82 / 0.9870 | 20.55 / 0.8084 | 19.48 / 0.8792 |
| Normal | RGB noise | 39.17 / 0.9898 | 20.17 / 0.7821 | 35.55 / 0.9855 | 19.98 / 0.6918 | 19.48 / 0.8792 |
| Normal | IR noise | 34.19 / 0.9401 | 20.29 / 0.7942 | 33.03 / 0.9376 | 20.55 / 0.8084 | 19.12 / 0.6607 |
| Normal | Both noisy | 33.70 / 0.9388 | 20.15 / 0.7722 | 32.82 / 0.9363 | 19.98 / 0.6918 | 19.12 / 0.6607 |
| Poor light | Original | 51.79 / 0.9969 | 17.31 / 0.5721 | 36.24 / 0.9897 | 17.36 / 0.5892 | 14.88 / 0.7774 |
| Poor light | RGB noise | 30.09 / 0.9728 | 16.31 / 0.4183 | 35.02 / 0.9810 | 16.79 / 0.3891 | 14.88 / 0.7774 |
| Poor light | IR noise | 40.18 / 0.9601 | 17.30 / 0.5694 | 34.81 / 0.9420 | 17.36 / 0.5892 | 14.74 / 0.4876 |
| Poor light | Both noisy | 29.52 / 0.9383 | 16.24 / 0.4031 | 33.93 / 0.9477 | 16.79 / 0.3891 | 14.74 / 0.4876 |
| Black RGB | Original | 46.25 / 0.9949 | 14.41 / 0.1138 | 38.61 / 0.9818 | 14.32 / 0.0856 | 14.23 / 0.7376 |
| Black RGB | RGB noise | 22.33 / 0.8421 | 14.32 / 0.0872 | 38.85 / 0.9750 | 14.99 / 0.2303 | 14.23 / 0.7376 |
| Black RGB | IR noise | 39.61 / 0.9335 | 14.37 / 0.1028 | 36.79 / 0.9409 | 14.32 / 0.0856 | 14.14 / 0.4249 |
| Black RGB | Both noisy | 22.22 / 0.8017 | 14.32 / 0.0860 | 37.35 / 0.9358 | 14.99 / 0.2303 | 14.14 / 0.4249 |


### Detection detail

| Lighting | Corruption | Method | Images | Boxes | mAP50 | mAP50:95 | Precision@.25 | Recall@.25 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Normal | Original | Classical | 128 | 128 | 100.00 | 83.77 | 100.00 | 57.03 |
| Normal | Original | Original DVN | 128 | 128 | 100.00 | 74.69 | 100.00 | 100.00 |
| Normal | Original | Proposed | 128 | 128 | 100.00 | 82.47 | 100.00 | 57.03 |
| Normal | Original | RGB only | 128 | 128 | 87.50 | 66.62 | 75.26 | 57.03 |
| Normal | Original | IR only | 128 | 128 | 81.05 | 67.23 | 67.68 | 86.72 |
| Normal | RGB noise | Classical | 128 | 128 | 100.00 | 83.54 | 100.00 | 57.03 |
| Normal | RGB noise | Original DVN | 128 | 128 | 100.00 | 78.10 | 100.00 | 100.00 |
| Normal | RGB noise | Proposed | 128 | 128 | 100.00 | 82.11 | 100.00 | 57.03 |
| Normal | RGB noise | RGB only | 128 | 128 | 99.34 | 79.39 | 96.94 | 74.22 |
| Normal | RGB noise | IR only | 128 | 128 | 81.05 | 67.23 | 67.68 | 86.72 |
| Normal | IR noise | Classical | 128 | 128 | 96.70 | 76.55 | 93.59 | 57.03 |
| Normal | IR noise | Original DVN | 128 | 128 | 100.00 | 75.71 | 100.00 | 100.00 |
| Normal | IR noise | Proposed | 128 | 128 | 100.00 | 84.70 | 100.00 | 57.03 |
| Normal | IR noise | RGB only | 128 | 128 | 87.50 | 66.62 | 75.26 | 57.03 |
| Normal | IR noise | IR only | 128 | 128 | 34.01 | 28.59 | 56.14 | 50.00 |
| Normal | Both noisy | Classical | 128 | 128 | 98.02 | 76.90 | 94.81 | 57.03 |
| Normal | Both noisy | Original DVN | 128 | 128 | 100.00 | 78.99 | 100.00 | 100.00 |
| Normal | Both noisy | Proposed | 128 | 128 | 100.00 | 84.18 | 100.00 | 57.03 |
| Normal | Both noisy | RGB only | 128 | 128 | 99.34 | 79.39 | 96.94 | 74.22 |
| Normal | Both noisy | IR only | 128 | 128 | 34.01 | 28.59 | 56.14 | 50.00 |
| Poor light | Original | Classical | 22 | 22 | 28.50 | 27.10 | 48.15 | 59.09 |
| Poor light | Original | Original DVN | 22 | 22 | 31.82 | 28.74 | 61.90 | 59.09 |
| Poor light | Original | Proposed | 22 | 22 | 85.59 | 80.36 | 82.61 | 86.36 |
| Poor light | Original | RGB only | 22 | 22 | 82.18 | 75.87 | 53.33 | 72.73 |
| Poor light | Original | IR only | 22 | 22 | 88.75 | 82.36 | 55.56 | 90.91 |
| Poor light | RGB noise | Classical | 22 | 22 | 34.53 | 33.48 | 44.83 | 59.09 |
| Poor light | RGB noise | Original DVN | 22 | 22 | 93.92 | 84.53 | 80.77 | 95.45 |
| Poor light | RGB noise | Proposed | 22 | 22 | 90.11 | 83.33 | 80.77 | 95.45 |
| Poor light | RGB noise | RGB only | 22 | 22 | 34.65 | 18.46 | 0.00 | 0.00 |
| Poor light | RGB noise | IR only | 22 | 22 | 88.75 | 82.36 | 55.56 | 90.91 |
| Poor light | IR noise | Classical | 22 | 22 | 21.16 | 20.29 | 14.06 | 40.91 |
| Poor light | IR noise | Original DVN | 22 | 22 | 40.69 | 38.75 | 63.64 | 63.64 |
| Poor light | IR noise | Proposed | 22 | 22 | 62.71 | 61.76 | 56.25 | 81.82 |
| Poor light | IR noise | RGB only | 22 | 22 | 82.18 | 75.87 | 53.33 | 72.73 |
| Poor light | IR noise | IR only | 22 | 22 | 70.68 | 63.83 | 72.00 | 81.82 |
| Poor light | Both noisy | Classical | 22 | 22 | 39.60 | 39.07 | 30.61 | 68.18 |
| Poor light | Both noisy | Original DVN | 22 | 22 | 86.84 | 81.46 | 73.68 | 63.64 |
| Poor light | Both noisy | Proposed | 22 | 22 | 95.62 | 90.77 | 73.33 | 100.00 |
| Poor light | Both noisy | RGB only | 22 | 22 | 34.65 | 18.46 | 0.00 | 0.00 |
| Poor light | Both noisy | IR only | 22 | 22 | 70.68 | 63.83 | 72.00 | 81.82 |
| Black RGB | Original | Classical | 112 | 112 | 53.07 | 36.51 | 54.84 | 75.89 |
| Black RGB | Original | Original DVN | 112 | 112 | 4.39 | 1.03 | 1.33 | 0.89 |
| Black RGB | Original | Proposed | 112 | 112 | 58.14 | 38.89 | 67.57 | 66.96 |
| Black RGB | Original | RGB only | 112 | 112 | 3.39 | 0.78 | 1.32 | 0.89 |
| Black RGB | Original | IR only | 112 | 112 | 47.17 | 31.04 | 52.31 | 60.71 |
| Black RGB | RGB noise | Classical | 112 | 112 | 35.92 | 22.14 | 50.56 | 40.18 |
| Black RGB | RGB noise | Original DVN | 112 | 112 | 3.51 | 0.80 | 1.35 | 0.89 |
| Black RGB | RGB noise | Proposed | 112 | 112 | 49.10 | 30.87 | 63.73 | 58.04 |
| Black RGB | RGB noise | RGB only | 112 | 112 | 5.24 | 1.10 | 3.70 | 2.68 |
| Black RGB | RGB noise | IR only | 112 | 112 | 47.17 | 31.04 | 52.31 | 60.71 |
| Black RGB | IR noise | Classical | 112 | 112 | 47.28 | 30.49 | 47.37 | 64.29 |
| Black RGB | IR noise | Original DVN | 112 | 112 | 3.62 | 0.80 | 1.30 | 0.89 |
| Black RGB | IR noise | Proposed | 112 | 112 | 44.37 | 25.70 | 70.24 | 52.68 |
| Black RGB | IR noise | RGB only | 112 | 112 | 3.39 | 0.78 | 1.32 | 0.89 |
| Black RGB | IR noise | IR only | 112 | 112 | 36.52 | 25.26 | 59.26 | 28.57 |
| Black RGB | Both noisy | Classical | 112 | 112 | 26.02 | 17.15 | 37.14 | 34.82 |
| Black RGB | Both noisy | Original DVN | 112 | 112 | 3.54 | 0.87 | 1.33 | 0.89 |
| Black RGB | Both noisy | Proposed | 112 | 112 | 41.57 | 23.19 | 66.67 | 53.57 |
| Black RGB | Both noisy | RGB only | 112 | 112 | 5.24 | 1.10 | 3.70 | 2.68 |
| Black RGB | Both noisy | IR only | 112 | 112 | 36.52 | 25.26 | 59.26 | 28.57 |

### Nonfruit edge error (lower is better)

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 0.003544 | 0.017587 | 0.006455 |
| Normal | RGB noise | 0.003620 | 0.018103 | 0.006701 |
| Normal | IR noise | 0.012960 | 0.017910 | 0.013442 |
| Normal | Both noisy | 0.012927 | 0.018469 | 0.013465 |
| Poor light | Original | 0.001754 | 0.008479 | 0.002959 |
| Poor light | RGB noise | 0.002824 | 0.009036 | 0.004157 |
| Poor light | IR noise | 0.007351 | 0.008606 | 0.008367 |
| Poor light | Both noisy | 0.006999 | 0.009389 | 0.007230 |
| Black RGB | Original | 0.002021 | 0.008935 | 0.004539 |
| Black RGB | RGB noise | 0.004977 | 0.008890 | 0.005337 |
| Black RGB | IR noise | 0.007170 | 0.008976 | 0.006996 |
| Black RGB | Both noisy | 0.007286 | 0.008883 | 0.007493 |

### Method wins by condition

| Lighting | Corruption | Fruit mAP50 | Nonfruit PSNR | Nonfruit SSIM |
|---|---|---|---|---|
| Normal | Original | Classical/Original DVN/Proposed | Classical | Classical |
| Normal | RGB noise | Classical/Original DVN/Proposed | Classical | Classical |
| Normal | IR noise | Original DVN/Proposed | Classical | Classical |
| Normal | Both noisy | Original DVN/Proposed | Classical | Classical |
| Poor light | Original | Proposed | Classical | Classical |
| Poor light | RGB noise | Original DVN | Proposed | Proposed |
| Poor light | IR noise | Proposed | Classical | Classical |
| Poor light | Both noisy | Proposed | Proposed | Proposed |
| Black RGB | Original | Proposed | Classical | Classical |
| Black RGB | RGB noise | Proposed | Proposed | Proposed |
| Black RGB | IR noise | Classical | Classical | Proposed |
| Black RGB | Both noisy | Proposed | Proposed | Proposed |



## Public validation — 729 items

### Fruit mAP50 (%)

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 51.11 | 38.88 | 50.66 | 50.10 | 43.47 |
| Normal | RGB noise | 50.79 | 35.47 | 50.35 | 46.51 | 43.47 |
| Normal | IR noise | 49.45 | 41.58 | 48.69 | 50.10 | 22.78 |
| Normal | Both noisy | 49.69 | 40.52 | 48.40 | 46.51 | 22.78 |
| Poor light | Original | 47.06 | 29.70 | 48.09 | 36.73 | 43.47 |
| Poor light | RGB noise | 39.51 | 17.05 | 42.81 | 1.05 | 43.47 |
| Poor light | IR noise | 47.71 | 30.07 | 47.55 | 36.73 | 23.40 |
| Poor light | Both noisy | 39.85 | 10.25 | 46.69 | 1.05 | 23.40 |
| Black RGB | Original | 37.42 | 1.86 | 37.00 | 1.69 | 43.47 |
| Black RGB | RGB noise | 18.28 | 2.35 | 30.04 | 0.75 | 43.47 |
| Black RGB | IR noise | 32.93 | 2.61 | 36.52 | 1.69 | 21.55 |
| Black RGB | Both noisy | 14.78 | 1.47 | 30.96 | 0.75 | 21.55 |


### Nonfruit PSNR / SSIM

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 46.27 / 0.9914 | 26.44 / 0.8484 | 43.58 / 0.9878 | 26.03 / 0.8401 | 25.44 / 0.9052 |
| Normal | RGB noise | 38.76 / 0.9850 | 24.67 / 0.6833 | 41.65 / 0.9832 | 23.46 / 0.5570 | 25.44 / 0.9052 |
| Normal | IR noise | 38.90 / 0.9475 | 26.50 / 0.8477 | 38.54 / 0.9522 | 26.03 / 0.8401 | 22.62 / 0.4199 |
| Normal | Both noisy | 36.06 / 0.9496 | 24.32 / 0.6334 | 37.94 / 0.9532 | 23.46 / 0.5570 | 22.62 / 0.4199 |
| Poor light | Original | 49.55 / 0.9937 | 24.95 / 0.4699 | 44.51 / 0.9886 | 24.91 / 0.4545 | 22.72 / 0.7703 |
| Poor light | RGB noise | 35.82 / 0.9723 | 23.30 / 0.0953 | 39.19 / 0.9768 | 24.30 / 0.5565 | 22.72 / 0.7703 |
| Poor light | IR noise | 41.48 / 0.9560 | 24.76 / 0.4332 | 40.77 / 0.9601 | 24.91 / 0.4545 | 20.78 / 0.3429 |
| Poor light | Both noisy | 34.76 / 0.9480 | 23.29 / 0.0957 | 38.00 / 0.9604 | 24.30 / 0.5565 | 20.78 / 0.3429 |
| Black RGB | Original | 50.52 / 0.9934 | 23.34 / 0.1767 | 42.92 / 0.9816 | 23.00 / 0.0758 | 22.89 / 0.7646 |
| Black RGB | RGB noise | 33.05 / 0.9312 | 23.02 / 0.0860 | 42.93 / 0.9762 | 23.71 / 0.5161 | 22.89 / 0.7646 |
| Black RGB | IR noise | 41.20 / 0.9500 | 23.13 / 0.1109 | 39.67 / 0.9652 | 23.00 / 0.0758 | 20.97 / 0.3451 |
| Black RGB | Both noisy | 32.32 / 0.9082 | 23.01 / 0.0815 | 40.87 / 0.9604 | 23.71 / 0.5161 | 20.97 / 0.3451 |


### Detection detail

| Lighting | Corruption | Method | Images | Boxes | mAP50 | mAP50:95 | Precision@.25 | Recall@.25 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Normal | Original | Classical | 67 | 212 | 51.11 | 37.63 | 56.44 | 59.91 |
| Normal | Original | Original DVN | 67 | 212 | 38.88 | 28.28 | 56.29 | 44.34 |
| Normal | Original | Proposed | 67 | 212 | 50.66 | 38.05 | 58.33 | 62.74 |
| Normal | Original | RGB only | 67 | 212 | 50.10 | 38.55 | 57.03 | 68.87 |
| Normal | Original | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Normal | RGB noise | Classical | 67 | 212 | 50.79 | 37.08 | 56.19 | 59.91 |
| Normal | RGB noise | Original DVN | 67 | 212 | 35.47 | 26.49 | 52.94 | 42.45 |
| Normal | RGB noise | Proposed | 67 | 212 | 50.35 | 37.74 | 57.33 | 60.85 |
| Normal | RGB noise | RGB only | 67 | 212 | 46.51 | 32.72 | 53.94 | 61.32 |
| Normal | RGB noise | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Normal | IR noise | Classical | 67 | 212 | 49.45 | 34.18 | 58.29 | 58.02 |
| Normal | IR noise | Original DVN | 67 | 212 | 41.58 | 29.96 | 60.39 | 43.87 |
| Normal | IR noise | Proposed | 67 | 212 | 48.69 | 34.30 | 61.06 | 59.91 |
| Normal | IR noise | RGB only | 67 | 212 | 50.10 | 38.55 | 57.03 | 68.87 |
| Normal | IR noise | IR only | 67 | 212 | 22.78 | 17.00 | 41.30 | 35.85 |
| Normal | Both noisy | Classical | 67 | 212 | 49.69 | 34.47 | 57.01 | 57.55 |
| Normal | Both noisy | Original DVN | 67 | 212 | 40.52 | 27.73 | 60.00 | 42.45 |
| Normal | Both noisy | Proposed | 67 | 212 | 48.40 | 34.13 | 60.77 | 59.91 |
| Normal | Both noisy | RGB only | 67 | 212 | 46.51 | 32.72 | 53.94 | 61.32 |
| Normal | Both noisy | IR only | 67 | 212 | 22.78 | 17.00 | 41.30 | 35.85 |
| Poor light | Original | Classical | 67 | 212 | 47.06 | 34.90 | 56.02 | 57.08 |
| Poor light | Original | Original DVN | 67 | 212 | 29.70 | 20.15 | 43.86 | 35.38 |
| Poor light | Original | Proposed | 67 | 212 | 48.09 | 35.39 | 56.68 | 58.02 |
| Poor light | Original | RGB only | 67 | 212 | 36.73 | 26.53 | 50.23 | 50.47 |
| Poor light | Original | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Poor light | RGB noise | Classical | 67 | 212 | 39.51 | 30.90 | 51.10 | 54.72 |
| Poor light | RGB noise | Original DVN | 67 | 212 | 17.05 | 12.96 | 32.48 | 17.92 |
| Poor light | RGB noise | Proposed | 67 | 212 | 42.81 | 32.91 | 54.21 | 54.72 |
| Poor light | RGB noise | RGB only | 67 | 212 | 1.05 | 0.68 | 8.33 | 1.42 |
| Poor light | RGB noise | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Poor light | IR noise | Classical | 67 | 212 | 47.71 | 34.05 | 56.31 | 54.72 |
| Poor light | IR noise | Original DVN | 67 | 212 | 30.07 | 20.59 | 45.62 | 34.43 |
| Poor light | IR noise | Proposed | 67 | 212 | 47.55 | 32.58 | 62.64 | 53.77 |
| Poor light | IR noise | RGB only | 67 | 212 | 36.73 | 26.53 | 50.23 | 50.47 |
| Poor light | IR noise | IR only | 67 | 212 | 23.40 | 17.01 | 39.88 | 32.55 |
| Poor light | Both noisy | Classical | 67 | 212 | 39.85 | 27.71 | 47.57 | 46.23 |
| Poor light | Both noisy | Original DVN | 67 | 212 | 10.25 | 7.51 | 33.33 | 11.32 |
| Poor light | Both noisy | Proposed | 67 | 212 | 46.69 | 31.84 | 60.54 | 52.83 |
| Poor light | Both noisy | RGB only | 67 | 212 | 1.05 | 0.68 | 8.33 | 1.42 |
| Poor light | Both noisy | IR only | 67 | 212 | 23.40 | 17.01 | 39.88 | 32.55 |
| Black RGB | Original | Classical | 67 | 212 | 37.42 | 29.49 | 46.84 | 52.36 |
| Black RGB | Original | Original DVN | 67 | 212 | 1.86 | 1.13 | 20.00 | 2.36 |
| Black RGB | Original | Proposed | 67 | 212 | 37.00 | 29.10 | 47.32 | 50.00 |
| Black RGB | Original | RGB only | 67 | 212 | 1.69 | 0.75 | 19.23 | 2.36 |
| Black RGB | Original | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Black RGB | RGB noise | Classical | 67 | 212 | 18.28 | 14.21 | 27.78 | 28.30 |
| Black RGB | RGB noise | Original DVN | 67 | 212 | 2.35 | 1.49 | 19.23 | 2.36 |
| Black RGB | RGB noise | Proposed | 67 | 212 | 30.04 | 24.40 | 46.51 | 37.74 |
| Black RGB | RGB noise | RGB only | 67 | 212 | 0.75 | 0.43 | 5.13 | 0.94 |
| Black RGB | RGB noise | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Black RGB | IR noise | Classical | 67 | 212 | 32.93 | 25.09 | 43.30 | 39.62 |
| Black RGB | IR noise | Original DVN | 67 | 212 | 2.61 | 1.24 | 17.86 | 2.36 |
| Black RGB | IR noise | Proposed | 67 | 212 | 36.52 | 25.00 | 50.93 | 38.68 |
| Black RGB | IR noise | RGB only | 67 | 212 | 1.69 | 0.75 | 19.23 | 2.36 |
| Black RGB | IR noise | IR only | 67 | 212 | 21.55 | 15.93 | 41.34 | 34.91 |
| Black RGB | Both noisy | Classical | 67 | 212 | 14.78 | 11.20 | 25.73 | 25.00 |
| Black RGB | Both noisy | Original DVN | 67 | 212 | 1.47 | 0.80 | 20.83 | 2.36 |
| Black RGB | Both noisy | Proposed | 67 | 212 | 30.96 | 22.49 | 51.33 | 36.32 |
| Black RGB | Both noisy | RGB only | 67 | 212 | 0.75 | 0.43 | 5.13 | 0.94 |
| Black RGB | Both noisy | IR only | 67 | 212 | 21.55 | 15.93 | 41.34 | 34.91 |

### Nonfruit edge error (lower is better)

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 0.002592 | 0.007181 | 0.003756 |
| Normal | RGB noise | 0.002833 | 0.007141 | 0.004302 |
| Normal | IR noise | 0.007389 | 0.007270 | 0.006823 |
| Normal | Both noisy | 0.006779 | 0.007314 | 0.007130 |
| Poor light | Original | 0.001971 | 0.005023 | 0.003131 |
| Poor light | RGB noise | 0.002589 | 0.005077 | 0.003687 |
| Poor light | IR noise | 0.006088 | 0.005116 | 0.005557 |
| Poor light | Both noisy | 0.005137 | 0.005090 | 0.005298 |
| Black RGB | Original | 0.001936 | 0.005140 | 0.003351 |
| Black RGB | RGB noise | 0.003302 | 0.005113 | 0.003974 |
| Black RGB | IR noise | 0.006550 | 0.005179 | 0.005021 |
| Black RGB | Both noisy | 0.005572 | 0.005107 | 0.005463 |

### Method wins by condition

| Lighting | Corruption | Fruit mAP50 | Nonfruit PSNR | Nonfruit SSIM |
|---|---|---|---|---|
| Normal | Original | Classical | Classical | Classical |
| Normal | RGB noise | Classical | Proposed | Classical |
| Normal | IR noise | Classical | Classical | Proposed |
| Normal | Both noisy | Classical | Proposed | Proposed |
| Poor light | Original | Proposed | Classical | Classical |
| Poor light | RGB noise | Proposed | Proposed | Proposed |
| Poor light | IR noise | Classical | Classical | Proposed |
| Poor light | Both noisy | Proposed | Proposed | Proposed |
| Black RGB | Original | Classical | Classical | Classical |
| Black RGB | RGB noise | Proposed | Proposed | Proposed |
| Black RGB | IR noise | Proposed | Classical | Proposed |
| Black RGB | Both noisy | Proposed | Proposed | Proposed |



## Full v11 — 2,436 pairs, includes fitted/tuning samples

### Fruit mAP50 (%)

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 81.34 | 92.99 | 89.31 | 82.99 | 81.22 |
| Normal | RGB noise | 80.99 | 81.56 | 90.30 | 99.50 | 81.22 |
| Normal | IR noise | 83.30 | 94.47 | 88.02 | 82.99 | 45.77 |
| Normal | Both noisy | 83.70 | 83.32 | 88.54 | 99.50 | 45.77 |
| Poor light | Original | 62.02 | 21.49 | 87.52 | 65.21 | 68.62 |
| Poor light | RGB noise | 66.74 | 58.53 | 96.88 | 8.13 | 68.62 |
| Poor light | IR noise | 66.42 | 31.17 | 88.62 | 65.21 | 62.37 |
| Poor light | Both noisy | 81.55 | 59.41 | 98.27 | 8.13 | 62.37 |
| Black RGB | Original | 53.77 | 4.69 | 55.17 | 5.44 | 43.55 |
| Black RGB | RGB noise | 37.78 | 4.12 | 46.16 | 5.94 | 43.55 |
| Black RGB | IR noise | 48.36 | 4.40 | 43.86 | 5.44 | 30.68 |
| Black RGB | Both noisy | 30.56 | 3.97 | 40.69 | 5.94 | 30.68 |


### Nonfruit PSNR / SSIM

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 41.06 / 0.9899 | 20.19 / 0.8139 | 36.10 / 0.9877 | 20.39 / 0.8247 | 20.36 / 0.8851 |
| Normal | RGB noise | 39.20 / 0.9891 | 20.10 / 0.7965 | 35.82 / 0.9866 | 19.90 / 0.7031 | 20.36 / 0.8851 |
| Normal | IR noise | 34.33 / 0.9410 | 20.18 / 0.8090 | 33.25 / 0.9378 | 20.39 / 0.8247 | 19.86 / 0.6508 |
| Normal | Both noisy | 33.93 / 0.9404 | 20.08 / 0.7885 | 33.07 / 0.9372 | 19.90 / 0.7031 | 19.86 / 0.6508 |
| Poor light | Original | 49.48 / 0.9944 | 17.09 / 0.5239 | 34.57 / 0.9780 | 17.18 / 0.5373 | 14.49 / 0.7485 |
| Poor light | RGB noise | 30.01 / 0.9638 | 15.93 / 0.3651 | 34.49 / 0.9773 | 16.53 / 0.3530 | 14.49 / 0.7485 |
| Poor light | IR noise | 39.52 / 0.9553 | 17.07 / 0.5216 | 33.43 / 0.9391 | 17.18 / 0.5373 | 14.23 / 0.4859 |
| Poor light | Both noisy | 29.09 / 0.9246 | 15.87 / 0.3529 | 33.37 / 0.9424 | 16.53 / 0.3530 | 14.23 / 0.4859 |
| Black RGB | Original | 46.04 / 0.9951 | 13.43 / 0.0804 | 38.17 / 0.9839 | 13.35 / 0.0583 | 13.26 / 0.7315 |
| Black RGB | RGB noise | 21.32 / 0.8396 | 13.35 / 0.0596 | 38.42 / 0.9769 | 14.00 / 0.2033 | 13.26 / 0.7315 |
| Black RGB | IR noise | 39.60 / 0.9453 | 13.40 / 0.0745 | 36.50 / 0.9482 | 13.35 / 0.0583 | 13.20 / 0.4390 |
| Black RGB | Both noisy | 21.23 / 0.8048 | 13.35 / 0.0586 | 37.00 / 0.9418 | 14.00 / 0.2033 | 13.20 / 0.4390 |


### Detection detail

| Lighting | Corruption | Method | Images | Boxes | mAP50 | mAP50:95 | Precision@.25 | Recall@.25 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Normal | Original | Classical | 811 | 811 | 81.34 | 66.23 | 75.75 | 59.31 |
| Normal | Original | Original DVN | 811 | 811 | 92.99 | 69.33 | 89.20 | 86.56 |
| Normal | Original | Proposed | 811 | 811 | 89.31 | 72.71 | 86.95 | 58.32 |
| Normal | Original | RGB only | 811 | 811 | 82.99 | 62.45 | 72.12 | 60.30 |
| Normal | Original | IR only | 811 | 811 | 81.22 | 65.60 | 73.61 | 81.50 |
| Normal | RGB noise | Classical | 811 | 811 | 80.99 | 66.04 | 75.47 | 59.56 |
| Normal | RGB noise | Original DVN | 811 | 811 | 81.56 | 61.36 | 84.25 | 81.13 |
| Normal | RGB noise | Proposed | 811 | 811 | 90.30 | 73.57 | 87.57 | 59.06 |
| Normal | RGB noise | RGB only | 811 | 811 | 99.50 | 76.95 | 97.94 | 64.36 |
| Normal | RGB noise | IR only | 811 | 811 | 81.22 | 65.60 | 73.61 | 81.50 |
| Normal | IR noise | Classical | 811 | 811 | 83.30 | 67.61 | 75.27 | 60.42 |
| Normal | IR noise | Original DVN | 811 | 811 | 94.47 | 71.18 | 89.76 | 86.44 |
| Normal | IR noise | Proposed | 811 | 811 | 88.02 | 72.63 | 87.20 | 54.62 |
| Normal | IR noise | RGB only | 811 | 811 | 82.99 | 62.45 | 72.12 | 60.30 |
| Normal | IR noise | IR only | 811 | 811 | 45.77 | 35.65 | 58.14 | 53.27 |
| Normal | Both noisy | Classical | 811 | 811 | 83.70 | 67.75 | 76.80 | 60.42 |
| Normal | Both noisy | Original DVN | 811 | 811 | 83.32 | 63.78 | 84.49 | 79.90 |
| Normal | Both noisy | Proposed | 811 | 811 | 88.54 | 73.01 | 87.67 | 54.38 |
| Normal | Both noisy | RGB only | 811 | 811 | 99.50 | 76.95 | 97.94 | 64.36 |
| Normal | Both noisy | IR only | 811 | 811 | 45.77 | 35.65 | 58.14 | 53.27 |
| Poor light | Original | Classical | 181 | 181 | 62.02 | 41.10 | 44.44 | 64.09 |
| Poor light | Original | Original DVN | 181 | 181 | 21.49 | 19.26 | 51.60 | 53.59 |
| Poor light | Original | Proposed | 181 | 181 | 87.52 | 66.12 | 66.67 | 81.77 |
| Poor light | Original | RGB only | 181 | 181 | 65.21 | 50.52 | 61.86 | 73.48 |
| Poor light | Original | IR only | 181 | 181 | 68.62 | 43.39 | 43.03 | 78.45 |
| Poor light | RGB noise | Classical | 181 | 181 | 66.74 | 44.80 | 40.86 | 58.01 |
| Poor light | RGB noise | Original DVN | 181 | 181 | 58.53 | 51.53 | 69.70 | 88.95 |
| Poor light | RGB noise | Proposed | 181 | 181 | 96.88 | 75.51 | 73.64 | 97.24 |
| Poor light | RGB noise | RGB only | 181 | 181 | 8.13 | 5.12 | 0.70 | 0.55 |
| Poor light | RGB noise | IR only | 181 | 181 | 68.62 | 43.39 | 43.03 | 78.45 |
| Poor light | IR noise | Classical | 181 | 181 | 66.42 | 48.36 | 30.99 | 65.75 |
| Poor light | IR noise | Original DVN | 181 | 181 | 31.17 | 28.43 | 54.69 | 58.01 |
| Poor light | IR noise | Proposed | 181 | 181 | 88.62 | 71.84 | 65.76 | 93.37 |
| Poor light | IR noise | RGB only | 181 | 181 | 65.21 | 50.52 | 61.86 | 73.48 |
| Poor light | IR noise | IR only | 181 | 181 | 62.37 | 46.24 | 53.27 | 62.98 |
| Poor light | Both noisy | Classical | 181 | 181 | 81.55 | 63.23 | 41.64 | 81.22 |
| Poor light | Both noisy | Original DVN | 181 | 181 | 59.41 | 53.03 | 74.37 | 81.77 |
| Poor light | Both noisy | Proposed | 181 | 181 | 98.27 | 78.56 | 70.70 | 100.00 |
| Poor light | Both noisy | RGB only | 181 | 181 | 8.13 | 5.12 | 0.70 | 0.55 |
| Poor light | Both noisy | IR only | 181 | 181 | 62.37 | 46.24 | 53.27 | 62.98 |
| Black RGB | Original | Classical | 238 | 238 | 53.77 | 36.06 | 55.03 | 73.53 |
| Black RGB | Original | Original DVN | 238 | 238 | 4.69 | 0.93 | 6.61 | 3.36 |
| Black RGB | Original | Proposed | 238 | 238 | 55.17 | 36.80 | 64.78 | 62.61 |
| Black RGB | Original | RGB only | 238 | 238 | 5.44 | 1.02 | 5.79 | 2.94 |
| Black RGB | Original | IR only | 238 | 238 | 43.55 | 27.56 | 46.20 | 63.87 |
| Black RGB | RGB noise | Classical | 238 | 238 | 37.78 | 24.90 | 47.25 | 36.13 |
| Black RGB | RGB noise | Original DVN | 238 | 238 | 4.12 | 0.83 | 5.88 | 2.94 |
| Black RGB | RGB noise | Proposed | 238 | 238 | 46.16 | 29.11 | 63.87 | 51.26 |
| Black RGB | RGB noise | RGB only | 238 | 238 | 5.94 | 1.21 | 8.16 | 5.04 |
| Black RGB | RGB noise | IR only | 238 | 238 | 43.55 | 27.56 | 46.20 | 63.87 |
| Black RGB | IR noise | Classical | 238 | 238 | 48.36 | 31.11 | 48.66 | 68.91 |
| Black RGB | IR noise | Original DVN | 238 | 238 | 4.40 | 0.84 | 6.40 | 3.36 |
| Black RGB | IR noise | Proposed | 238 | 238 | 43.86 | 25.86 | 67.02 | 53.78 |
| Black RGB | IR noise | RGB only | 238 | 238 | 5.44 | 1.02 | 5.79 | 2.94 |
| Black RGB | IR noise | IR only | 238 | 238 | 30.68 | 20.49 | 48.84 | 35.29 |
| Black RGB | Both noisy | Classical | 238 | 238 | 30.56 | 19.70 | 37.09 | 33.19 |
| Black RGB | Both noisy | Original DVN | 238 | 238 | 3.97 | 0.83 | 5.83 | 2.94 |
| Black RGB | Both noisy | Proposed | 238 | 238 | 40.69 | 23.50 | 61.45 | 46.22 |
| Black RGB | Both noisy | RGB only | 238 | 238 | 5.94 | 1.21 | 8.16 | 5.04 |
| Black RGB | Both noisy | IR only | 238 | 238 | 30.68 | 20.49 | 48.84 | 35.29 |

### Nonfruit edge error (lower is better)

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 0.003797 | 0.016404 | 0.006104 |
| Normal | RGB noise | 0.003850 | 0.016910 | 0.006332 |
| Normal | IR noise | 0.012667 | 0.016677 | 0.013075 |
| Normal | Both noisy | 0.012648 | 0.017237 | 0.013099 |
| Poor light | Original | 0.002120 | 0.009380 | 0.003446 |
| Poor light | RGB noise | 0.003221 | 0.009875 | 0.004661 |
| Poor light | IR noise | 0.007320 | 0.009479 | 0.008766 |
| Poor light | Both noisy | 0.007138 | 0.010135 | 0.007751 |
| Black RGB | Original | 0.001998 | 0.009313 | 0.004458 |
| Black RGB | RGB noise | 0.005160 | 0.009255 | 0.005330 |
| Black RGB | IR noise | 0.007157 | 0.009353 | 0.007096 |
| Black RGB | Both noisy | 0.007454 | 0.009249 | 0.007659 |

### Method wins by condition

| Lighting | Corruption | Fruit mAP50 | Nonfruit PSNR | Nonfruit SSIM |
|---|---|---|---|---|
| Normal | Original | Original DVN | Classical | Classical |
| Normal | RGB noise | Proposed | Classical | Classical |
| Normal | IR noise | Original DVN | Classical | Classical |
| Normal | Both noisy | Proposed | Classical | Classical |
| Poor light | Original | Proposed | Classical | Classical |
| Poor light | RGB noise | Proposed | Proposed | Proposed |
| Poor light | IR noise | Proposed | Classical | Classical |
| Poor light | Both noisy | Proposed | Proposed | Proposed |
| Black RGB | Original | Proposed | Classical | Classical |
| Black RGB | RGB noise | Proposed | Proposed | Proposed |
| Black RGB | IR noise | Classical | Classical | Proposed |
| Black RGB | Both noisy | Proposed | Proposed | Proposed |



## Adaptation ablation

The architecture and detector are unchanged between these two rows. Only camera adaptation differs. Macro values weight the 12 lighting/noise cells equally. These numbers are computed after selection is frozen and do not select a checkpoint.

| Population | Variant | Fruit mAP50 (%) | Nonfruit PSNR | Nonfruit SSIM |
|---|---|---:|---:|---:|
| Withheld camera | Without camera adaptation | 61.66 | 35.49 | 0.9595 |
| Withheld camera | Released proposed | 77.27 | 35.74 | 0.9617 |
| Public validation | Without camera adaptation | 42.96 | 41.29 | 0.9732 |
| Public validation | Released proposed | 43.15 | 40.88 | 0.9705 |



Public quality uses the original unmasked public convention; camera quality uses validity masks. Both measure agreement with a fixed POSTECH pseudo-reference, not physical clean radiance. The classical method shares related HSV/guided-filter operations with the teacher. Synthetic no-light RGB contains no measured color. See DATASETS.md for source/annotation/spectral limitations.

Per-class AP, true/false positives, misses and support counts are retained in the score JSONL files. A class with zero target boxes has null AP rather than an invented score.

## Supplementary fruit image-fidelity diagnostic

The prespecified fruit target is detection; the separate nonfruit track supplies the image-fidelity gates. After selection, teacher agreement on the 262 camera fruit evaluation pairs changed from 36.68 to 35.85 dB (-0.83 dB), and SSIM from 0.95713 to 0.95628. Poor-light fruit PSNR changed from 37.82 to 36.06 dB. Thus the detection gain does not imply that every fused fruit image is closer to the teacher. This descriptive diagnostic did not select the checkpoint. [Raw paired evidence](../provenance/studies/quality_revision/fruit_fidelity_diagnostic.json).


## Supplementary dark-only class experiment

[Apple/banana task, original orange audit, fresh Jetson metrics and reproduction](DARK_CLASS_ABLATION.md). This additional study leaves the primary three-class results unchanged.

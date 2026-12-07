# Full public and collected-data results

The main collected-data table uses withheld temporal blocks. Full-v11 tables are retrospective descriptions and include camera training/tuning rows. Public results use reused public validation, not a fresh test. AP is in percent; PSNR is dB. Each row is evaluated on the same samples across methods. Fruit and nonfruit quality are separate tasks.

## Lighting averages

Each value averages the four corruption cases equally. These summaries do not replace the per-case tables. Fruit mAP50 and nonfruit quality measure different tasks.

**Performance varies with lighting.** Averaged over the four corruption cases, camera poor-light fruit detection remains stronger with original DVN (63.32% mAP50) than with the proposed model (39.07%). Classical fusion also retains higher camera PSNR/SSIM in normal and poor light. The proposed model's largest camera gains are in synthetic black RGB: 48.24% mAP50 and 37.94 dB / 0.9571 SSIM, versus classical 40.58% and 32.60 / 0.8931. It is not the best method in every condition.

### Withheld camera blocks

| Lighting | Method | Fruit mAP50 (%) | Nonfruit PSNR (dB) | Nonfruit SSIM |
|---|---|---:|---:|---:|
| Normal | Classical | 98.68 | 37.24 | 0.9650 |
| Normal | Original DVN | 100.00 | 20.23 | 0.7872 |
| Normal | Proposed | 99.14 | 35.07 | 0.9621 |
| Poor light | Classical | 30.95 | 37.89 | 0.9670 |
| Poor light | Original DVN | 63.32 | 16.79 | 0.4907 |
| Poor light | Proposed | 39.07 | 34.46 | 0.9650 |
| Black RGB | Classical | 40.58 | 32.60 | 0.8931 |
| Black RGB | Original DVN | 3.76 | 14.36 | 0.0974 |
| Black RGB | Proposed | 48.24 | 37.94 | 0.9571 |

### Public validation

| Lighting | Method | Fruit mAP50 (%) | Nonfruit PSNR (dB) | Nonfruit SSIM |
|---|---|---:|---:|---:|
| Normal | Classical | 50.26 | 40.00 | 0.9684 |
| Normal | Original DVN | 39.12 | 25.48 | 0.7532 |
| Normal | Proposed | 49.40 | 40.42 | 0.9700 |
| Poor light | Classical | 43.53 | 40.40 | 0.9675 |
| Poor light | Original DVN | 21.77 | 24.07 | 0.2735 |
| Poor light | Proposed | 46.19 | 40.42 | 0.9726 |
| Black RGB | Classical | 25.85 | 39.27 | 0.9457 |
| Black RGB | Original DVN | 2.07 | 23.13 | 0.1138 |
| Black RGB | Proposed | 34.54 | 41.72 | 0.9731 |

## Withheld camera blocks — 477 pairs

### Fruit mAP50 (%)

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 100.00 | 100.00 | 100.00 | 87.50 | 81.05 |
| Normal | RGB noise | 100.00 | 100.00 | 100.00 | 99.34 | 81.05 |
| Normal | IR noise | 96.70 | 100.00 | 98.83 | 87.50 | 34.01 |
| Normal | Both noisy | 98.02 | 100.00 | 97.74 | 99.34 | 34.01 |
| Poor light | Original | 28.50 | 31.82 | 31.82 | 82.18 | 88.75 |
| Poor light | RGB noise | 34.53 | 93.92 | 34.59 | 34.65 | 88.75 |
| Poor light | IR noise | 21.16 | 40.69 | 40.79 | 82.18 | 70.68 |
| Poor light | Both noisy | 39.60 | 86.84 | 49.07 | 34.65 | 70.68 |
| Black RGB | Original | 53.07 | 4.39 | 57.95 | 3.39 | 47.17 |
| Black RGB | RGB noise | 35.92 | 3.51 | 48.36 | 5.24 | 47.17 |
| Black RGB | IR noise | 47.28 | 3.62 | 44.26 | 3.39 | 36.52 |
| Black RGB | Both noisy | 26.02 | 3.54 | 42.39 | 5.24 | 36.52 |


### Nonfruit PSNR / SSIM

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 41.92 / 0.9911 | 20.31 / 0.8005 | 37.11 / 0.9873 | 20.55 / 0.8084 | 19.48 / 0.8792 |
| Normal | RGB noise | 39.17 / 0.9898 | 20.17 / 0.7821 | 36.48 / 0.9862 | 19.98 / 0.6918 | 19.48 / 0.8792 |
| Normal | IR noise | 34.19 / 0.9401 | 20.29 / 0.7942 | 33.53 / 0.9381 | 20.55 / 0.8084 | 19.12 / 0.6607 |
| Normal | Both noisy | 33.70 / 0.9388 | 20.15 / 0.7722 | 33.18 / 0.9368 | 19.98 / 0.6918 | 19.12 / 0.6607 |
| Poor light | Original | 51.79 / 0.9969 | 17.31 / 0.5721 | 36.93 / 0.9895 | 17.36 / 0.5892 | 14.88 / 0.7774 |
| Poor light | RGB noise | 30.09 / 0.9728 | 16.31 / 0.4183 | 33.29 / 0.9808 | 16.79 / 0.3891 | 14.88 / 0.7774 |
| Poor light | IR noise | 40.18 / 0.9601 | 17.30 / 0.5694 | 35.18 / 0.9418 | 17.36 / 0.5892 | 14.74 / 0.4876 |
| Poor light | Both noisy | 29.52 / 0.9383 | 16.24 / 0.4031 | 32.43 / 0.9477 | 16.79 / 0.3891 | 14.74 / 0.4876 |
| Black RGB | Original | 46.25 / 0.9949 | 14.41 / 0.1138 | 38.77 / 0.9804 | 14.32 / 0.0856 | 14.23 / 0.7376 |
| Black RGB | RGB noise | 22.33 / 0.8421 | 14.32 / 0.0872 | 38.90 / 0.9772 | 14.99 / 0.2303 | 14.23 / 0.7376 |
| Black RGB | IR noise | 39.61 / 0.9335 | 14.37 / 0.1028 | 36.84 / 0.9418 | 14.32 / 0.0856 | 14.14 / 0.4249 |
| Black RGB | Both noisy | 22.22 / 0.8017 | 14.32 / 0.0860 | 37.24 / 0.9292 | 14.99 / 0.2303 | 14.14 / 0.4249 |


### Detection detail

| Lighting | Corruption | Method | Images | Boxes | mAP50 | mAP50:95 | Precision@.25 | Recall@.25 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Normal | Original | Classical | 128 | 128 | 100.00 | 83.77 | 100.00 | 57.03 |
| Normal | Original | Original DVN | 128 | 128 | 100.00 | 74.69 | 100.00 | 100.00 |
| Normal | Original | Proposed | 128 | 128 | 100.00 | 82.69 | 100.00 | 57.03 |
| Normal | Original | RGB only | 128 | 128 | 87.50 | 66.62 | 75.26 | 57.03 |
| Normal | Original | IR only | 128 | 128 | 81.05 | 67.23 | 67.68 | 86.72 |
| Normal | RGB noise | Classical | 128 | 128 | 100.00 | 83.54 | 100.00 | 57.03 |
| Normal | RGB noise | Original DVN | 128 | 128 | 100.00 | 78.10 | 100.00 | 100.00 |
| Normal | RGB noise | Proposed | 128 | 128 | 100.00 | 82.48 | 100.00 | 57.03 |
| Normal | RGB noise | RGB only | 128 | 128 | 99.34 | 79.39 | 96.94 | 74.22 |
| Normal | RGB noise | IR only | 128 | 128 | 81.05 | 67.23 | 67.68 | 86.72 |
| Normal | IR noise | Classical | 128 | 128 | 96.70 | 76.55 | 93.59 | 57.03 |
| Normal | IR noise | Original DVN | 128 | 128 | 100.00 | 75.71 | 100.00 | 100.00 |
| Normal | IR noise | Proposed | 128 | 128 | 98.83 | 83.27 | 97.33 | 57.03 |
| Normal | IR noise | RGB only | 128 | 128 | 87.50 | 66.62 | 75.26 | 57.03 |
| Normal | IR noise | IR only | 128 | 128 | 34.01 | 28.59 | 56.14 | 50.00 |
| Normal | Both noisy | Classical | 128 | 128 | 98.02 | 76.90 | 94.81 | 57.03 |
| Normal | Both noisy | Original DVN | 128 | 128 | 100.00 | 78.99 | 100.00 | 100.00 |
| Normal | Both noisy | Proposed | 128 | 128 | 97.74 | 82.17 | 100.00 | 57.03 |
| Normal | Both noisy | RGB only | 128 | 128 | 99.34 | 79.39 | 96.94 | 74.22 |
| Normal | Both noisy | IR only | 128 | 128 | 34.01 | 28.59 | 56.14 | 50.00 |
| Poor light | Original | Classical | 22 | 22 | 28.50 | 27.10 | 48.15 | 59.09 |
| Poor light | Original | Original DVN | 22 | 22 | 31.82 | 28.74 | 61.90 | 59.09 |
| Poor light | Original | Proposed | 22 | 22 | 31.82 | 30.59 | 60.87 | 63.64 |
| Poor light | Original | RGB only | 22 | 22 | 82.18 | 75.87 | 53.33 | 72.73 |
| Poor light | Original | IR only | 22 | 22 | 88.75 | 82.36 | 55.56 | 90.91 |
| Poor light | RGB noise | Classical | 22 | 22 | 34.53 | 33.48 | 44.83 | 59.09 |
| Poor light | RGB noise | Original DVN | 22 | 22 | 93.92 | 84.53 | 80.77 | 95.45 |
| Poor light | RGB noise | Proposed | 22 | 22 | 34.59 | 32.86 | 54.17 | 59.09 |
| Poor light | RGB noise | RGB only | 22 | 22 | 34.65 | 18.46 | 0.00 | 0.00 |
| Poor light | RGB noise | IR only | 22 | 22 | 88.75 | 82.36 | 55.56 | 90.91 |
| Poor light | IR noise | Classical | 22 | 22 | 21.16 | 20.29 | 14.06 | 40.91 |
| Poor light | IR noise | Original DVN | 22 | 22 | 40.69 | 38.75 | 63.64 | 63.64 |
| Poor light | IR noise | Proposed | 22 | 22 | 40.79 | 40.79 | 46.67 | 63.64 |
| Poor light | IR noise | RGB only | 22 | 22 | 82.18 | 75.87 | 53.33 | 72.73 |
| Poor light | IR noise | IR only | 22 | 22 | 70.68 | 63.83 | 72.00 | 81.82 |
| Poor light | Both noisy | Classical | 22 | 22 | 39.60 | 39.07 | 30.61 | 68.18 |
| Poor light | Both noisy | Original DVN | 22 | 22 | 86.84 | 81.46 | 73.68 | 63.64 |
| Poor light | Both noisy | Proposed | 22 | 22 | 49.07 | 47.69 | 46.67 | 63.64 |
| Poor light | Both noisy | RGB only | 22 | 22 | 34.65 | 18.46 | 0.00 | 0.00 |
| Poor light | Both noisy | IR only | 22 | 22 | 70.68 | 63.83 | 72.00 | 81.82 |
| Black RGB | Original | Classical | 112 | 112 | 53.07 | 36.51 | 54.84 | 75.89 |
| Black RGB | Original | Original DVN | 112 | 112 | 4.39 | 1.03 | 1.33 | 0.89 |
| Black RGB | Original | Proposed | 112 | 112 | 57.95 | 38.97 | 67.26 | 67.86 |
| Black RGB | Original | RGB only | 112 | 112 | 3.39 | 0.78 | 1.32 | 0.89 |
| Black RGB | Original | IR only | 112 | 112 | 47.17 | 31.04 | 52.31 | 60.71 |
| Black RGB | RGB noise | Classical | 112 | 112 | 35.92 | 22.14 | 50.56 | 40.18 |
| Black RGB | RGB noise | Original DVN | 112 | 112 | 3.51 | 0.80 | 1.35 | 0.89 |
| Black RGB | RGB noise | Proposed | 112 | 112 | 48.36 | 29.23 | 64.65 | 57.14 |
| Black RGB | RGB noise | RGB only | 112 | 112 | 5.24 | 1.10 | 3.70 | 2.68 |
| Black RGB | RGB noise | IR only | 112 | 112 | 47.17 | 31.04 | 52.31 | 60.71 |
| Black RGB | IR noise | Classical | 112 | 112 | 47.28 | 30.49 | 47.37 | 64.29 |
| Black RGB | IR noise | Original DVN | 112 | 112 | 3.62 | 0.80 | 1.30 | 0.89 |
| Black RGB | IR noise | Proposed | 112 | 112 | 44.26 | 25.28 | 68.29 | 50.00 |
| Black RGB | IR noise | RGB only | 112 | 112 | 3.39 | 0.78 | 1.32 | 0.89 |
| Black RGB | IR noise | IR only | 112 | 112 | 36.52 | 25.26 | 59.26 | 28.57 |
| Black RGB | Both noisy | Classical | 112 | 112 | 26.02 | 17.15 | 37.14 | 34.82 |
| Black RGB | Both noisy | Original DVN | 112 | 112 | 3.54 | 0.87 | 1.33 | 0.89 |
| Black RGB | Both noisy | Proposed | 112 | 112 | 42.39 | 22.86 | 66.67 | 51.79 |
| Black RGB | Both noisy | RGB only | 112 | 112 | 5.24 | 1.10 | 3.70 | 2.68 |
| Black RGB | Both noisy | IR only | 112 | 112 | 36.52 | 25.26 | 59.26 | 28.57 |

### Nonfruit edge error (lower is better)

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 0.003544 | 0.017587 | 0.006195 |
| Normal | RGB noise | 0.003620 | 0.018103 | 0.006439 |
| Normal | IR noise | 0.012960 | 0.017910 | 0.013286 |
| Normal | Both noisy | 0.012927 | 0.018469 | 0.013289 |
| Poor light | Original | 0.001754 | 0.008479 | 0.002843 |
| Poor light | RGB noise | 0.002824 | 0.009036 | 0.004066 |
| Poor light | IR noise | 0.007351 | 0.008606 | 0.008384 |
| Poor light | Both noisy | 0.006999 | 0.009389 | 0.007156 |
| Black RGB | Original | 0.002021 | 0.008935 | 0.004524 |
| Black RGB | RGB noise | 0.004977 | 0.008890 | 0.005284 |
| Black RGB | IR noise | 0.007170 | 0.008976 | 0.006887 |
| Black RGB | Both noisy | 0.007286 | 0.008883 | 0.007379 |

### Method wins by condition

| Lighting | Corruption | Fruit mAP50 | Nonfruit PSNR | Nonfruit SSIM |
|---|---|---|---|---|
| Normal | Original | Classical/Original DVN/Proposed | Classical | Classical |
| Normal | RGB noise | Classical/Original DVN/Proposed | Classical | Classical |
| Normal | IR noise | Original DVN | Classical | Classical |
| Normal | Both noisy | Original DVN | Classical | Classical |
| Poor light | Original | Original DVN/Proposed | Classical | Classical |
| Poor light | RGB noise | Original DVN | Proposed | Proposed |
| Poor light | IR noise | Proposed | Classical | Classical |
| Poor light | Both noisy | Original DVN | Proposed | Proposed |
| Black RGB | Original | Proposed | Classical | Classical |
| Black RGB | RGB noise | Proposed | Proposed | Proposed |
| Black RGB | IR noise | Classical | Classical | Proposed |
| Black RGB | Both noisy | Proposed | Proposed | Proposed |



## Public validation — 729 items

### Fruit mAP50 (%)

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 51.11 | 38.88 | 49.73 | 50.10 | 43.47 |
| Normal | RGB noise | 50.79 | 35.47 | 49.83 | 46.51 | 43.47 |
| Normal | IR noise | 49.45 | 41.58 | 48.70 | 50.10 | 22.78 |
| Normal | Both noisy | 49.69 | 40.52 | 49.32 | 46.51 | 22.78 |
| Poor light | Original | 47.06 | 29.70 | 47.71 | 36.73 | 43.47 |
| Poor light | RGB noise | 39.51 | 17.05 | 44.29 | 1.05 | 43.47 |
| Poor light | IR noise | 47.71 | 30.07 | 46.92 | 36.73 | 23.40 |
| Poor light | Both noisy | 39.85 | 10.25 | 45.86 | 1.05 | 23.40 |
| Black RGB | Original | 37.42 | 1.86 | 39.35 | 1.69 | 43.47 |
| Black RGB | RGB noise | 18.28 | 2.35 | 30.60 | 0.75 | 43.47 |
| Black RGB | IR noise | 32.93 | 2.61 | 37.00 | 1.69 | 21.55 |
| Black RGB | Both noisy | 14.78 | 1.47 | 31.21 | 0.75 | 21.55 |


### Nonfruit PSNR / SSIM

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 46.27 / 0.9914 | 26.44 / 0.8484 | 43.70 / 0.9880 | 26.03 / 0.8401 | 25.44 / 0.9052 |
| Normal | RGB noise | 38.76 / 0.9850 | 24.67 / 0.6833 | 41.51 / 0.9835 | 23.46 / 0.5570 | 25.44 / 0.9052 |
| Normal | IR noise | 38.90 / 0.9475 | 26.50 / 0.8477 | 38.52 / 0.9527 | 26.03 / 0.8401 | 22.62 / 0.4199 |
| Normal | Both noisy | 36.06 / 0.9496 | 24.32 / 0.6334 | 37.96 / 0.9560 | 23.46 / 0.5570 | 22.62 / 0.4199 |
| Poor light | Original | 49.55 / 0.9937 | 24.95 / 0.4699 | 44.03 / 0.9855 | 24.91 / 0.4545 | 22.72 / 0.7703 |
| Poor light | RGB noise | 35.82 / 0.9723 | 23.30 / 0.0953 | 38.97 / 0.9798 | 24.30 / 0.5565 | 22.72 / 0.7703 |
| Poor light | IR noise | 41.48 / 0.9560 | 24.76 / 0.4332 | 40.96 / 0.9625 | 24.91 / 0.4545 | 20.78 / 0.3429 |
| Poor light | Both noisy | 34.76 / 0.9480 | 23.29 / 0.0957 | 37.71 / 0.9626 | 24.30 / 0.5565 | 20.78 / 0.3429 |
| Black RGB | Original | 50.52 / 0.9934 | 23.34 / 0.1767 | 43.02 / 0.9812 | 23.00 / 0.0758 | 22.89 / 0.7646 |
| Black RGB | RGB noise | 33.05 / 0.9312 | 23.02 / 0.0860 | 43.42 / 0.9815 | 23.71 / 0.5161 | 22.89 / 0.7646 |
| Black RGB | IR noise | 41.20 / 0.9500 | 23.13 / 0.1109 | 39.66 / 0.9678 | 23.00 / 0.0758 | 20.97 / 0.3451 |
| Black RGB | Both noisy | 32.32 / 0.9082 | 23.01 / 0.0815 | 40.81 / 0.9619 | 23.71 / 0.5161 | 20.97 / 0.3451 |


### Detection detail

| Lighting | Corruption | Method | Images | Boxes | mAP50 | mAP50:95 | Precision@.25 | Recall@.25 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Normal | Original | Classical | 67 | 212 | 51.11 | 37.63 | 56.44 | 59.91 |
| Normal | Original | Original DVN | 67 | 212 | 38.88 | 28.28 | 56.29 | 44.34 |
| Normal | Original | Proposed | 67 | 212 | 49.73 | 37.16 | 58.22 | 61.79 |
| Normal | Original | RGB only | 67 | 212 | 50.10 | 38.55 | 57.03 | 68.87 |
| Normal | Original | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Normal | RGB noise | Classical | 67 | 212 | 50.79 | 37.08 | 56.19 | 59.91 |
| Normal | RGB noise | Original DVN | 67 | 212 | 35.47 | 26.49 | 52.94 | 42.45 |
| Normal | RGB noise | Proposed | 67 | 212 | 49.83 | 37.52 | 57.85 | 60.85 |
| Normal | RGB noise | RGB only | 67 | 212 | 46.51 | 32.72 | 53.94 | 61.32 |
| Normal | RGB noise | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Normal | IR noise | Classical | 67 | 212 | 49.45 | 34.18 | 58.29 | 58.02 |
| Normal | IR noise | Original DVN | 67 | 212 | 41.58 | 29.96 | 60.39 | 43.87 |
| Normal | IR noise | Proposed | 67 | 212 | 48.70 | 33.93 | 60.98 | 58.96 |
| Normal | IR noise | RGB only | 67 | 212 | 50.10 | 38.55 | 57.03 | 68.87 |
| Normal | IR noise | IR only | 67 | 212 | 22.78 | 17.00 | 41.30 | 35.85 |
| Normal | Both noisy | Classical | 67 | 212 | 49.69 | 34.47 | 57.01 | 57.55 |
| Normal | Both noisy | Original DVN | 67 | 212 | 40.52 | 27.73 | 60.00 | 42.45 |
| Normal | Both noisy | Proposed | 67 | 212 | 49.32 | 34.35 | 60.29 | 59.43 |
| Normal | Both noisy | RGB only | 67 | 212 | 46.51 | 32.72 | 53.94 | 61.32 |
| Normal | Both noisy | IR only | 67 | 212 | 22.78 | 17.00 | 41.30 | 35.85 |
| Poor light | Original | Classical | 67 | 212 | 47.06 | 34.90 | 56.02 | 57.08 |
| Poor light | Original | Original DVN | 67 | 212 | 29.70 | 20.15 | 43.86 | 35.38 |
| Poor light | Original | Proposed | 67 | 212 | 47.71 | 35.00 | 56.68 | 58.02 |
| Poor light | Original | RGB only | 67 | 212 | 36.73 | 26.53 | 50.23 | 50.47 |
| Poor light | Original | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Poor light | RGB noise | Classical | 67 | 212 | 39.51 | 30.90 | 51.10 | 54.72 |
| Poor light | RGB noise | Original DVN | 67 | 212 | 17.05 | 12.96 | 32.48 | 17.92 |
| Poor light | RGB noise | Proposed | 67 | 212 | 44.29 | 32.88 | 52.73 | 54.72 |
| Poor light | RGB noise | RGB only | 67 | 212 | 1.05 | 0.68 | 8.33 | 1.42 |
| Poor light | RGB noise | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Poor light | IR noise | Classical | 67 | 212 | 47.71 | 34.05 | 56.31 | 54.72 |
| Poor light | IR noise | Original DVN | 67 | 212 | 30.07 | 20.59 | 45.62 | 34.43 |
| Poor light | IR noise | Proposed | 67 | 212 | 46.92 | 32.23 | 61.50 | 54.25 |
| Poor light | IR noise | RGB only | 67 | 212 | 36.73 | 26.53 | 50.23 | 50.47 |
| Poor light | IR noise | IR only | 67 | 212 | 23.40 | 17.01 | 39.88 | 32.55 |
| Poor light | Both noisy | Classical | 67 | 212 | 39.85 | 27.71 | 47.57 | 46.23 |
| Poor light | Both noisy | Original DVN | 67 | 212 | 10.25 | 7.51 | 33.33 | 11.32 |
| Poor light | Both noisy | Proposed | 67 | 212 | 45.86 | 31.01 | 60.23 | 50.00 |
| Poor light | Both noisy | RGB only | 67 | 212 | 1.05 | 0.68 | 8.33 | 1.42 |
| Poor light | Both noisy | IR only | 67 | 212 | 23.40 | 17.01 | 39.88 | 32.55 |
| Black RGB | Original | Classical | 67 | 212 | 37.42 | 29.49 | 46.84 | 52.36 |
| Black RGB | Original | Original DVN | 67 | 212 | 1.86 | 1.13 | 20.00 | 2.36 |
| Black RGB | Original | Proposed | 67 | 212 | 39.35 | 29.91 | 46.79 | 48.11 |
| Black RGB | Original | RGB only | 67 | 212 | 1.69 | 0.75 | 19.23 | 2.36 |
| Black RGB | Original | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Black RGB | RGB noise | Classical | 67 | 212 | 18.28 | 14.21 | 27.78 | 28.30 |
| Black RGB | RGB noise | Original DVN | 67 | 212 | 2.35 | 1.49 | 19.23 | 2.36 |
| Black RGB | RGB noise | Proposed | 67 | 212 | 30.60 | 24.49 | 47.37 | 38.21 |
| Black RGB | RGB noise | RGB only | 67 | 212 | 0.75 | 0.43 | 5.13 | 0.94 |
| Black RGB | RGB noise | IR only | 67 | 212 | 43.47 | 32.73 | 54.94 | 60.38 |
| Black RGB | IR noise | Classical | 67 | 212 | 32.93 | 25.09 | 43.30 | 39.62 |
| Black RGB | IR noise | Original DVN | 67 | 212 | 2.61 | 1.24 | 17.86 | 2.36 |
| Black RGB | IR noise | Proposed | 67 | 212 | 37.00 | 24.75 | 53.33 | 41.51 |
| Black RGB | IR noise | RGB only | 67 | 212 | 1.69 | 0.75 | 19.23 | 2.36 |
| Black RGB | IR noise | IR only | 67 | 212 | 21.55 | 15.93 | 41.34 | 34.91 |
| Black RGB | Both noisy | Classical | 67 | 212 | 14.78 | 11.20 | 25.73 | 25.00 |
| Black RGB | Both noisy | Original DVN | 67 | 212 | 1.47 | 0.80 | 20.83 | 2.36 |
| Black RGB | Both noisy | Proposed | 67 | 212 | 31.21 | 22.59 | 53.06 | 36.79 |
| Black RGB | Both noisy | RGB only | 67 | 212 | 0.75 | 0.43 | 5.13 | 0.94 |
| Black RGB | Both noisy | IR only | 67 | 212 | 21.55 | 15.93 | 41.34 | 34.91 |

### Nonfruit edge error (lower is better)

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 0.002592 | 0.007181 | 0.003662 |
| Normal | RGB noise | 0.002833 | 0.007141 | 0.004203 |
| Normal | IR noise | 0.007389 | 0.007270 | 0.006856 |
| Normal | Both noisy | 0.006779 | 0.007314 | 0.006637 |
| Poor light | Original | 0.001971 | 0.005023 | 0.003088 |
| Poor light | RGB noise | 0.002589 | 0.005077 | 0.003658 |
| Poor light | IR noise | 0.006088 | 0.005116 | 0.005393 |
| Poor light | Both noisy | 0.005137 | 0.005090 | 0.005109 |
| Black RGB | Original | 0.001936 | 0.005140 | 0.003368 |
| Black RGB | RGB noise | 0.003302 | 0.005113 | 0.003951 |
| Black RGB | IR noise | 0.006550 | 0.005179 | 0.004861 |
| Black RGB | Both noisy | 0.005572 | 0.005107 | 0.005303 |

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
| Black RGB | Original | Proposed | Classical | Classical |
| Black RGB | RGB noise | Proposed | Proposed | Proposed |
| Black RGB | IR noise | Proposed | Classical | Proposed |
| Black RGB | Both noisy | Proposed | Proposed | Proposed |



## Full v11 — 2,436 pairs, includes fitted/tuning samples

### Fruit mAP50 (%)

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 81.34 | 92.99 | 87.22 | 82.99 | 81.22 |
| Normal | RGB noise | 80.99 | 81.56 | 87.26 | 99.50 | 81.22 |
| Normal | IR noise | 83.30 | 94.47 | 83.13 | 82.99 | 45.77 |
| Normal | Both noisy | 83.70 | 83.32 | 83.25 | 99.50 | 45.77 |
| Poor light | Original | 62.02 | 21.49 | 70.82 | 65.21 | 68.62 |
| Poor light | RGB noise | 66.74 | 58.53 | 74.66 | 8.13 | 68.62 |
| Poor light | IR noise | 66.42 | 31.17 | 62.24 | 65.21 | 62.37 |
| Poor light | Both noisy | 81.55 | 59.41 | 71.21 | 8.13 | 62.37 |
| Black RGB | Original | 53.77 | 4.69 | 54.70 | 5.44 | 43.55 |
| Black RGB | RGB noise | 37.78 | 4.12 | 45.60 | 5.94 | 43.55 |
| Black RGB | IR noise | 48.36 | 4.40 | 44.07 | 5.44 | 30.68 |
| Black RGB | Both noisy | 30.56 | 3.97 | 41.21 | 5.94 | 30.68 |


### Nonfruit PSNR / SSIM

| Lighting | Corruption | Classical | Original DVN | Proposed | RGB only | IR only |
|---|---|---:|---:|---:|---:|---:|
| Normal | Original | 41.06 / 0.9899 | 20.19 / 0.8139 | 37.28 / 0.9879 | 20.39 / 0.8247 | 20.36 / 0.8851 |
| Normal | RGB noise | 39.20 / 0.9891 | 20.10 / 0.7965 | 36.71 / 0.9871 | 19.90 / 0.7031 | 20.36 / 0.8851 |
| Normal | IR noise | 34.33 / 0.9410 | 20.18 / 0.8090 | 33.69 / 0.9381 | 20.39 / 0.8247 | 19.86 / 0.6508 |
| Normal | Both noisy | 33.93 / 0.9404 | 20.08 / 0.7885 | 33.40 / 0.9375 | 19.90 / 0.7031 | 19.86 / 0.6508 |
| Poor light | Original | 49.48 / 0.9944 | 17.09 / 0.5239 | 34.82 / 0.9739 | 17.18 / 0.5373 | 14.49 / 0.7485 |
| Poor light | RGB noise | 30.01 / 0.9638 | 15.93 / 0.3651 | 32.93 / 0.9740 | 16.53 / 0.3530 | 14.49 / 0.7485 |
| Poor light | IR noise | 39.52 / 0.9553 | 17.07 / 0.5216 | 33.58 / 0.9393 | 17.18 / 0.5373 | 14.23 / 0.4859 |
| Poor light | Both noisy | 29.09 / 0.9246 | 15.87 / 0.3529 | 32.00 / 0.9436 | 16.53 / 0.3530 | 14.23 / 0.4859 |
| Black RGB | Original | 46.04 / 0.9951 | 13.43 / 0.0804 | 38.35 / 0.9829 | 13.35 / 0.0583 | 13.26 / 0.7315 |
| Black RGB | RGB noise | 21.32 / 0.8396 | 13.35 / 0.0596 | 38.45 / 0.9785 | 14.00 / 0.2033 | 13.26 / 0.7315 |
| Black RGB | IR noise | 39.60 / 0.9453 | 13.40 / 0.0745 | 36.58 / 0.9486 | 13.35 / 0.0583 | 13.20 / 0.4390 |
| Black RGB | Both noisy | 21.23 / 0.8048 | 13.35 / 0.0586 | 36.92 / 0.9377 | 14.00 / 0.2033 | 13.20 / 0.4390 |


### Detection detail

| Lighting | Corruption | Method | Images | Boxes | mAP50 | mAP50:95 | Precision@.25 | Recall@.25 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Normal | Original | Classical | 811 | 811 | 81.34 | 66.23 | 75.75 | 59.31 |
| Normal | Original | Original DVN | 811 | 811 | 92.99 | 69.33 | 89.20 | 86.56 |
| Normal | Original | Proposed | 811 | 811 | 87.22 | 70.95 | 84.69 | 56.60 |
| Normal | Original | RGB only | 811 | 811 | 82.99 | 62.45 | 72.12 | 60.30 |
| Normal | Original | IR only | 811 | 811 | 81.22 | 65.60 | 73.61 | 81.50 |
| Normal | RGB noise | Classical | 811 | 811 | 80.99 | 66.04 | 75.47 | 59.56 |
| Normal | RGB noise | Original DVN | 811 | 811 | 81.56 | 61.36 | 84.25 | 81.13 |
| Normal | RGB noise | Proposed | 811 | 811 | 87.26 | 70.94 | 84.71 | 56.72 |
| Normal | RGB noise | RGB only | 811 | 811 | 99.50 | 76.95 | 97.94 | 64.36 |
| Normal | RGB noise | IR only | 811 | 811 | 81.22 | 65.60 | 73.61 | 81.50 |
| Normal | IR noise | Classical | 811 | 811 | 83.30 | 67.61 | 75.27 | 60.42 |
| Normal | IR noise | Original DVN | 811 | 811 | 94.47 | 71.18 | 89.76 | 86.44 |
| Normal | IR noise | Proposed | 811 | 811 | 83.13 | 68.12 | 77.26 | 52.77 |
| Normal | IR noise | RGB only | 811 | 811 | 82.99 | 62.45 | 72.12 | 60.30 |
| Normal | IR noise | IR only | 811 | 811 | 45.77 | 35.65 | 58.14 | 53.27 |
| Normal | Both noisy | Classical | 811 | 811 | 83.70 | 67.75 | 76.80 | 60.42 |
| Normal | Both noisy | Original DVN | 811 | 811 | 83.32 | 63.78 | 84.49 | 79.90 |
| Normal | Both noisy | Proposed | 811 | 811 | 83.25 | 67.98 | 78.22 | 53.14 |
| Normal | Both noisy | RGB only | 811 | 811 | 99.50 | 76.95 | 97.94 | 64.36 |
| Normal | Both noisy | IR only | 811 | 811 | 45.77 | 35.65 | 58.14 | 53.27 |
| Poor light | Original | Classical | 181 | 181 | 62.02 | 41.10 | 44.44 | 64.09 |
| Poor light | Original | Original DVN | 181 | 181 | 21.49 | 19.26 | 51.60 | 53.59 |
| Poor light | Original | Proposed | 181 | 181 | 70.82 | 50.57 | 51.26 | 67.40 |
| Poor light | Original | RGB only | 181 | 181 | 65.21 | 50.52 | 61.86 | 73.48 |
| Poor light | Original | IR only | 181 | 181 | 68.62 | 43.39 | 43.03 | 78.45 |
| Poor light | RGB noise | Classical | 181 | 181 | 66.74 | 44.80 | 40.86 | 58.01 |
| Poor light | RGB noise | Original DVN | 181 | 181 | 58.53 | 51.53 | 69.70 | 88.95 |
| Poor light | RGB noise | Proposed | 181 | 181 | 74.66 | 55.82 | 58.37 | 67.40 |
| Poor light | RGB noise | RGB only | 181 | 181 | 8.13 | 5.12 | 0.70 | 0.55 |
| Poor light | RGB noise | IR only | 181 | 181 | 68.62 | 43.39 | 43.03 | 78.45 |
| Poor light | IR noise | Classical | 181 | 181 | 66.42 | 48.36 | 30.99 | 65.75 |
| Poor light | IR noise | Original DVN | 181 | 181 | 31.17 | 28.43 | 54.69 | 58.01 |
| Poor light | IR noise | Proposed | 181 | 181 | 62.24 | 45.97 | 36.80 | 50.83 |
| Poor light | IR noise | RGB only | 181 | 181 | 65.21 | 50.52 | 61.86 | 73.48 |
| Poor light | IR noise | IR only | 181 | 181 | 62.37 | 46.24 | 53.27 | 62.98 |
| Poor light | Both noisy | Classical | 181 | 181 | 81.55 | 63.23 | 41.64 | 81.22 |
| Poor light | Both noisy | Original DVN | 181 | 181 | 59.41 | 53.03 | 74.37 | 81.77 |
| Poor light | Both noisy | Proposed | 181 | 181 | 71.21 | 54.24 | 46.04 | 70.72 |
| Poor light | Both noisy | RGB only | 181 | 181 | 8.13 | 5.12 | 0.70 | 0.55 |
| Poor light | Both noisy | IR only | 181 | 181 | 62.37 | 46.24 | 53.27 | 62.98 |
| Black RGB | Original | Classical | 238 | 238 | 53.77 | 36.06 | 55.03 | 73.53 |
| Black RGB | Original | Original DVN | 238 | 238 | 4.69 | 0.93 | 6.61 | 3.36 |
| Black RGB | Original | Proposed | 238 | 238 | 54.70 | 37.23 | 62.08 | 62.61 |
| Black RGB | Original | RGB only | 238 | 238 | 5.44 | 1.02 | 5.79 | 2.94 |
| Black RGB | Original | IR only | 238 | 238 | 43.55 | 27.56 | 46.20 | 63.87 |
| Black RGB | RGB noise | Classical | 238 | 238 | 37.78 | 24.90 | 47.25 | 36.13 |
| Black RGB | RGB noise | Original DVN | 238 | 238 | 4.12 | 0.83 | 5.88 | 2.94 |
| Black RGB | RGB noise | Proposed | 238 | 238 | 45.60 | 28.11 | 64.52 | 50.42 |
| Black RGB | RGB noise | RGB only | 238 | 238 | 5.94 | 1.21 | 8.16 | 5.04 |
| Black RGB | RGB noise | IR only | 238 | 238 | 43.55 | 27.56 | 46.20 | 63.87 |
| Black RGB | IR noise | Classical | 238 | 238 | 48.36 | 31.11 | 48.66 | 68.91 |
| Black RGB | IR noise | Original DVN | 238 | 238 | 4.40 | 0.84 | 6.40 | 3.36 |
| Black RGB | IR noise | Proposed | 238 | 238 | 44.07 | 25.67 | 65.46 | 53.36 |
| Black RGB | IR noise | RGB only | 238 | 238 | 5.44 | 1.02 | 5.79 | 2.94 |
| Black RGB | IR noise | IR only | 238 | 238 | 30.68 | 20.49 | 48.84 | 35.29 |
| Black RGB | Both noisy | Classical | 238 | 238 | 30.56 | 19.70 | 37.09 | 33.19 |
| Black RGB | Both noisy | Original DVN | 238 | 238 | 3.97 | 0.83 | 5.83 | 2.94 |
| Black RGB | Both noisy | Proposed | 238 | 238 | 41.21 | 23.36 | 61.71 | 45.38 |
| Black RGB | Both noisy | RGB only | 238 | 238 | 5.94 | 1.21 | 8.16 | 5.04 |
| Black RGB | Both noisy | IR only | 238 | 238 | 30.68 | 20.49 | 48.84 | 35.29 |

### Nonfruit edge error (lower is better)

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 0.003797 | 0.016404 | 0.005863 |
| Normal | RGB noise | 0.003850 | 0.016910 | 0.006087 |
| Normal | IR noise | 0.012667 | 0.016677 | 0.012925 |
| Normal | Both noisy | 0.012648 | 0.017237 | 0.012936 |
| Poor light | Original | 0.002120 | 0.009380 | 0.003366 |
| Poor light | RGB noise | 0.003221 | 0.009875 | 0.004598 |
| Poor light | IR noise | 0.007320 | 0.009479 | 0.008758 |
| Poor light | Both noisy | 0.007138 | 0.010135 | 0.007667 |
| Black RGB | Original | 0.001998 | 0.009313 | 0.004433 |
| Black RGB | RGB noise | 0.005160 | 0.009255 | 0.005271 |
| Black RGB | IR noise | 0.007157 | 0.009353 | 0.007008 |
| Black RGB | Both noisy | 0.007454 | 0.009249 | 0.007562 |

### Method wins by condition

| Lighting | Corruption | Fruit mAP50 | Nonfruit PSNR | Nonfruit SSIM |
|---|---|---|---|---|
| Normal | Original | Original DVN | Classical | Classical |
| Normal | RGB noise | Proposed | Classical | Classical |
| Normal | IR noise | Original DVN | Classical | Classical |
| Normal | Both noisy | Classical | Classical | Classical |
| Poor light | Original | Proposed | Classical | Classical |
| Poor light | RGB noise | Proposed | Proposed | Proposed |
| Poor light | IR noise | Classical | Classical | Classical |
| Poor light | Both noisy | Classical | Proposed | Proposed |
| Black RGB | Original | Proposed | Classical | Classical |
| Black RGB | RGB noise | Proposed | Proposed | Proposed |
| Black RGB | IR noise | Classical | Classical | Proposed |
| Black RGB | Both noisy | Proposed | Proposed | Proposed |



## Adaptation ablation

The architecture and detector are unchanged between these two rows. Only camera adaptation differs. Macro values weight the 12 lighting/noise cells equally. These numbers are computed after selection is frozen and do not select a checkpoint.

| Population | Variant | Fruit mAP50 (%) | Nonfruit PSNR | Nonfruit SSIM |
|---|---|---:|---:|---:|
| Withheld camera | Without camera adaptation | 61.66 | 35.49 | 0.9595 |
| Withheld camera | Released proposed | 62.15 | 35.82 | 0.9614 |
| Public validation | Without camera adaptation | 42.96 | 41.29 | 0.9732 |
| Public validation | Released proposed | 43.38 | 40.86 | 0.9719 |



Public quality uses the original unmasked public convention; camera quality uses validity masks. Both measure agreement with a fixed POSTECH pseudo-reference, not physical clean radiance. The classical method shares related HSV/guided-filter operations with the teacher. Synthetic no-light RGB contains no measured color. See DATASETS.md for source/annotation/spectral limitations.

Per-class AP, true/false positives, misses and support counts are retained in the score JSONL files. A class with zero target boxes has null AP rather than an invented score.

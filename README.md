# Robust RGB–IR Denoising and Fusion

Jingbin Lin · Jinglin Zheng · Yang Zhang  
ECE 253 project · [GitHub repository](https://github.com/JustinLinKK/IR-RGB-Noisy-Fusion) · December 7, 2026 release

We combine an aligned RGB image and an IR-sensitive camera image into a three-channel fused image. Our **proposed model** learns a residual correction around a differentiable fusion prior and refines details at native resolution. We compare it with a classical pipeline and the original released DVN, using the **same frozen fruit detector** for every method.

On the **477 withheld camera-block pairs**, the proposed model reaches **62.15% macro mAP50**, compared with 56.73% for classical fusion and 55.69% for original DVN. Its nonfruit macro quality is **35.82 dB / 0.9614 SSIM** (classical: 35.91 / 0.9417; DVN: 17.12 / 0.4585). These macro summaries weight the 12 lighting/corruption cells equally; detection and quality are not combined.

Camera adaptation was promoted after passing the predeclared tuning and public-retention gates. Against the public-pretrained architecture, withheld-camera macro mAP50 changes by **+0.49 percentage points**.

**Start here:** [reproduce the experiments](docs/REPRODUCE.md) · [dataset and label protocol](docs/DATASETS.md) · [full metrics](docs/RESULTS.md) · [public selection evidence](provenance/public_selection.json).

**Performance varies with lighting.** Averaged over the four corruption cases, camera poor-light fruit detection remains stronger with original DVN (63.32% mAP50) than with the proposed model (39.07%). Classical fusion also retains higher camera PSNR/SSIM in normal and poor light. The proposed model's largest camera gains are in synthetic black RGB: 48.24% mAP50 and 37.94 dB / 0.9571 SSIM, versus classical 40.58% and 32.60 / 0.8931. It is not the best method in every condition.

## Experiment at a glance

| Question | Data | Fixed target | Metrics |
|---|---|---|---|
| Does fusion preserve useful fruit information? | Public fruit proxy + 262 withheld camera fruit pairs | Reviewed apple/orange/banana boxes | mAP50, mAP50:95, precision, recall |
| Does fusion preserve clean scene structure under noise? | POSTECH public validation + 215 withheld camera nonfruit pairs | No-added-noise POSTECH teacher output | Masked PSNR, SSIM, edge error |

Nineteen fruit reflection cases are separate diagnostics. We report normal, poor-light and synthetic black-RGB conditions, each with original inputs, RGB-only noise, IR-only noise and noise in both inputs. Detection and image quality remain **two separate evaluations**.

## Proposed ML system

![Proposed fusion system](docs/diagrams/proposed_system.svg)

RGB and IR have separate four-scale encoders (16/32/64/128 channels). At each scale, a learned softmax gate combines their features. A decoder predicts a coarse residual; adding it to an HSV-value/IR-guided prior gives the coarse fusion. A 10→24→24→3 convolutional refinement receives RGB, IR, coarse fusion and RGB-minus-coarse. The output keeps the original image dimensions. A bounded four-channel restoration front end and signal-confidence prior stabilize the weak-RGB case.

Training uses POSTECH teacher fidelity: Charbonnier RGB error + 0.2 SSIM loss + 0.3 multiscale edge loss + 0.15 chroma loss, plus configured frozen-YOLO feature/box supervision and optional RGB MSE. The selected source recipe uses feature weight 0.03, box-loss weight 0.003, and extra MSE weight 0. The selected configuration and any public-box loss coefficient are in [train_proposed.json](configs/train_proposed.json). The teacher and detector remain frozen; camera training pixels and eligible fruit boxes adapt the fusion model, while tuning and evaluation blocks remain excluded from gradient updates. The frozen source-family split and its shared-session limits are documented in [ADAPTATION.md](docs/ADAPTATION.md).

## Classical system

![Classical fusion system](docs/diagrams/classical_system.svg)

The classical comparator estimates noise independently in each observed input, applies bilateral filtering, mixes HSV value and filtered IR with weights 0.5/0.5, and applies an IR-guided filter (radius 5, epsilon 1e-6). It receives the same corruptions and validity masks. Original DVN is a third comparator using its released checkpoint and a documented RGB/BGR, padding and precision adapter; it is distinct from the POSTECH teacher.

## Public training dataset workflow

![Public training dataset workflow](docs/diagrams/public_dataset.svg)

Collect aligned **POSTECH RGB** and **POSTECH IR** as separate inputs. Split by recording before augmentation. Three branches create noisy RGB, noisy IR, and a no-added-noise teacher fusion. Each sample therefore has **five images**: clean RGB, noisy RGB, clean IR, noisy IR, and teacher fusion. These form **four input pairs** sharing one target—not five independent training pairs. Noise is drawn during training; fixed seeds reproduce validation corruptions. [Export any sample as five PNGs](docs/REPRODUCE.md#inspect-five-image-samples).

The shipped public fusion cache contains 13,382 training and 729 validation items derived from 5,053/176 POSTECH frames and 1,092/67 Open Images fruit photographs. Normal, dim and black-RGB augmentation stays within each source split. The Open Images branch uses a **synthetic grayscale IR proxy**, explicitly distinguished from captured IR.

The detector follows a separate public-data branch: Open Images human fruit boxes → normal/grayscale augmentation → YOLO11m training → public validation selection → retain apple/orange/banana output channels → freeze detector. Its original four-class training used 1,505 training photographs and 124 validation photographs; 1,505 grayscale training variants stay in the training split. Lemon was subsequently removed from the task. Our camera images never train or select this detector.

## Our collected dataset and adaptation workflow

![Captured validation dataset workflow](docs/diagrams/camera_dataset.svg)

Capture with RGB and IR-sensitive cameras; select the calibration associated with the camera configuration; rectify, synchronize/check pairing, register and crop to a useful shared region. Retain source hashes, calibration/registration provenance and validity masks. Apply the same RGB-noise, IR-noise and clean-input teacher branches. For fruit, add and review bounding boxes on the fused reference and source views so localization correctness can be measured independently of image-similarity scores.

Black-RGB samples are a documented synthetic condition: a clear captured IR image is paired with constant-zero RGB. Useful crop variants share their source group. This does not establish physical RGB/IR alignment for a scene with no visible RGB signal.

| Content | Normal | Poor light | Black RGB | Total |
|---|---:|---:|---:|---:|
| Fruit (including diagnostics) | 811 | 181 | 257 | 1,249 |
| Nonfruit | 776 | 212 | 199 | 1,187 |
| Total | 1,587 | 393 | 456 | **2,436** |

## Adaptation and evaluation workflow

![Adaptation experiment](docs/diagrams/adaptation_experiment.svg)

Camera images adapt the proposed fusion model only. The teacher, three-class fruit detector, original DVN and classical parameters stay fixed. Related source frames stay together, and time-block boundaries exclude neighboring sensor-sequence positions. Camera-tuning gains must pass quality and public-retention gates before a checkpoint is promoted. This is a within-session study; the same environments and specimens can occur across partitions.

## Fruit detection results — withheld camera blocks

mAP50 in percent; higher is better. Same frozen YOLO11m-derived three-class detector throughout. Full mAP50:95, precision and recall are in [the detailed tables](docs/RESULTS.md).

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 100.00 | 100.00 | 100.00 |
| Normal | RGB noise | 100.00 | 100.00 | 100.00 |
| Normal | IR noise | 96.70 | 100.00 | 98.83 |
| Normal | Both noisy | 98.02 | 100.00 | 97.74 |
| Poor light | Original | 28.50 | 31.82 | 31.82 |
| Poor light | RGB noise | 34.53 | 93.92 | 34.59 |
| Poor light | IR noise | 21.16 | 40.69 | 40.79 |
| Poor light | Both noisy | 39.60 | 86.84 | 49.07 |
| Black RGB | Original | 53.07 | 4.39 | 57.95 |
| Black RGB | RGB noise | 35.92 | 3.51 | 48.36 |
| Black RGB | IR noise | 47.28 | 3.62 | 44.26 |
| Black RGB | Both noisy | 26.02 | 3.54 | 42.39 |


![Camera fruit detection](docs/figures/camera_map50.png)

## Nonfruit denoising/fusion results — withheld camera blocks

Each cell is **PSNR (dB) / SSIM** against the fixed POSTECH pseudo-reference; higher is better. Edge error is reported separately in [the detailed tables](docs/RESULTS.md).

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 41.92 / 0.9911 | 20.31 / 0.8005 | 37.11 / 0.9873 |
| Normal | RGB noise | 39.17 / 0.9898 | 20.17 / 0.7821 | 36.48 / 0.9862 |
| Normal | IR noise | 34.19 / 0.9401 | 20.29 / 0.7942 | 33.53 / 0.9381 |
| Normal | Both noisy | 33.70 / 0.9388 | 20.15 / 0.7722 | 33.18 / 0.9368 |
| Poor light | Original | 51.79 / 0.9969 | 17.31 / 0.5721 | 36.93 / 0.9895 |
| Poor light | RGB noise | 30.09 / 0.9728 | 16.31 / 0.4183 | 33.29 / 0.9808 |
| Poor light | IR noise | 40.18 / 0.9601 | 17.30 / 0.5694 | 35.18 / 0.9418 |
| Poor light | Both noisy | 29.52 / 0.9383 | 16.24 / 0.4031 | 32.43 / 0.9477 |
| Black RGB | Original | 46.25 / 0.9949 | 14.41 / 0.1138 | 38.77 / 0.9804 |
| Black RGB | RGB noise | 22.33 / 0.8421 | 14.32 / 0.0872 | 38.90 / 0.9772 |
| Black RGB | IR noise | 39.61 / 0.9335 | 14.37 / 0.1028 | 36.84 / 0.9418 |
| Black RGB | Both noisy | 22.22 / 0.8017 | 14.32 / 0.0860 | 37.24 / 0.9292 |


![Camera nonfruit SSIM](docs/figures/camera_ssim.png)

[Matched image comparisons and remaining failures](docs/examples/README.md).

## Public-dataset results

Public **validation**, reused for model development: 67 Open Images fruit photos with a labeled synthetic IR proxy (201 lighting variants), plus 176 POSTECH nonfruit frames (528 lighting variants). This is not an independent final public test. All three methods and RGB/IR controls use identical inputs and the same frozen detector.

### Fruit detection: mAP50 (%)

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 51.11 | 38.88 | 49.73 |
| Normal | RGB noise | 50.79 | 35.47 | 49.83 |
| Normal | IR noise | 49.45 | 41.58 | 48.70 |
| Normal | Both noisy | 49.69 | 40.52 | 49.32 |
| Poor light | Original | 47.06 | 29.70 | 47.71 |
| Poor light | RGB noise | 39.51 | 17.05 | 44.29 |
| Poor light | IR noise | 47.71 | 30.07 | 46.92 |
| Poor light | Both noisy | 39.85 | 10.25 | 45.86 |
| Black RGB | Original | 37.42 | 1.86 | 39.35 |
| Black RGB | RGB noise | 18.28 | 2.35 | 30.60 |
| Black RGB | IR noise | 32.93 | 2.61 | 37.00 |
| Black RGB | Both noisy | 14.78 | 1.47 | 31.21 |

### Nonfruit quality: PSNR (dB) / SSIM

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 46.27 / 0.9914 | 26.44 / 0.8484 | 43.70 / 0.9880 |
| Normal | RGB noise | 38.76 / 0.9850 | 24.67 / 0.6833 | 41.51 / 0.9835 |
| Normal | IR noise | 38.90 / 0.9475 | 26.50 / 0.8477 | 38.52 / 0.9527 |
| Normal | Both noisy | 36.06 / 0.9496 | 24.32 / 0.6334 | 37.96 / 0.9560 |
| Poor light | Original | 49.55 / 0.9937 | 24.95 / 0.4699 | 44.03 / 0.9855 |
| Poor light | RGB noise | 35.82 / 0.9723 | 23.30 / 0.0953 | 38.97 / 0.9798 |
| Poor light | IR noise | 41.48 / 0.9560 | 24.76 / 0.4332 | 40.96 / 0.9625 |
| Poor light | Both noisy | 34.76 / 0.9480 | 23.29 / 0.0957 | 37.71 / 0.9626 |
| Black RGB | Original | 50.52 / 0.9934 | 23.34 / 0.1767 | 43.02 / 0.9812 |
| Black RGB | RGB noise | 33.05 / 0.9312 | 23.02 / 0.0860 | 43.42 / 0.9815 |
| Black RGB | IR noise | 41.20 / 0.9500 | 23.13 / 0.1109 | 39.66 / 0.9678 |
| Black RGB | Both noisy | 32.32 / 0.9082 | 23.01 / 0.0815 | 40.81 / 0.9619 |

The proposed public macro mAP50 is 43.38% versus 39.88% classical and 20.99% DVN. Public nonfruit macro quality is 40.86 dB / 0.9719 SSIM. [Adaptation ablation and all controls](docs/RESULTS.md) show tradeoffs; no cross-dataset absolute-score equivalence is assumed.


## Reproduce

```bash
git lfs install
git clone https://github.com/JustinLinKK/IR-RGB-Noisy-Fusion.git
cd IR-RGB-Noisy-Fusion
git lfs pull
python scripts/unpack_assets.py --groups validation_v11
# Install the tested CUDA/Python environment as described in docs/REPRODUCE.md.
pip install -e .
python scripts/unpack_results.py
python -m ir_fusion_denoise.score --results results/frozen/own_results --partition evaluation --output runs/rescored
python -m ir_fusion_denoise.evaluate --output runs/validation
python -m ir_fusion_denoise.score --results runs/validation/own_results --partition evaluation --output runs/validation_scores
```

[REPRODUCE.md](docs/REPRODUCE.md) gives installation, verification, single-pair inference, native benchmark replay, public pretraining, camera adaptation and public-only detector retraining and teacher-reference regeneration. Dataset ZIP shards and all required weights use Git LFS. The release supplies **one proposed fusion checkpoint**, plus the fixed detector, teacher, original DVN and detector initialization weights. Historical fusion checkpoints are not release alternatives.

## Interpretation and limits

POSTECH outputs are model-generated pseudo-references, not measured clean ground truth. The teacher and classical comparator share related operations, which can favor classical fusion in image-similarity scores. Synthetic black RGB cannot recover measured color. Poor-light metadata distinguishes captured conditions from synthetic dimming. The OV2710 is IR-sensitive; spectral isolation is unverified, so its images are not claimed to be NIR-only measurements.

The release retains 788 independently verified pairs, 992 screened pairs and 656 synthetic-condition pairs. Fruit boxes are model-assisted and visually reviewed, not human-certified. Crop variants are correlated. Camera adaptation uses 1,399 training pairs, 391 tuning pairs and 477 evaluation pairs, with 169 boundary/diagnostic exclusions. Original broad leakage groups overlap these temporal partitions: this measures within-session adaptation, not unseen-scene generalization. Public validation and the camera benchmark were reused during development; neither is a new blind test. Full-v11 descriptive scores include training/tuning rows and are labeled separately. No new Jetson speed or power measurements are claimed. Regressions are retained in the result tables.

## Attribution

[POSTECH RGB–NIR dataset and fusion](https://divisonofficer.github.io/project_page_Pixel_aligned_RGB_NIR_Stereo/) · [Open Images](https://storage.googleapis.com/openimages/web/download_v6.html) · [third-party notices and citations](THIRD_PARTY_NOTICES.md). The repository's existing Apache-2.0 license is preserved; third-party data, weights and code retain their own terms and attribution.

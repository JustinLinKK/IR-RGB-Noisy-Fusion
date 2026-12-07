# Robust RGB–IR Denoising and Fusion

Jingbin Lin · Jinglin Zheng · Yang Zhang  
ECE 253 project · [GitHub repository](https://github.com/JustinLinKK/IR-RGB-Noisy-Fusion) · December 7, 2026 release

We combine an aligned RGB image and an IR-sensitive camera image into a three-channel fused image. Our **proposed model** learns a residual correction around a differentiable fusion prior and refines details at native resolution. We compare it with a classical pipeline and the original released DVN, using the **same frozen fruit detector** for every method.

On the **477 withheld camera-block pairs**, the proposed model reaches **77.27% macro mAP50**, compared with 56.73% for classical fusion and 55.69% for original DVN. Its nonfruit macro quality is **35.74 dB / 0.9617 SSIM** (classical: 35.91 / 0.9417; DVN: 17.12 / 0.4585). These macro summaries weight the 12 lighting/corruption cells equally; detection and quality are not combined.

Camera adaptation was promoted after passing the predeclared tuning and public-retention gates. Against the public-pretrained architecture, withheld-camera macro mAP50 changes by **+15.61 percentage points**.

**Start here:** [reproduce the experiments](docs/REPRODUCE.md) · [dataset and label protocol](docs/DATASETS.md) · [full metrics](docs/RESULTS.md) · [public selection evidence](provenance/public_selection.json).

**Results depend on lighting.** Averaged equally over the four corruption cases, poor-light camera fruit mAP50 is 83.51% for the proposed model, 30.95% for traditional fusion and 63.32% for original DVN. With synthetic black RGB, the corresponding values are 48.30%, 40.58% and 3.76%. Detection and teacher-reference image quality remain separate outcomes; all condition-level wins and regressions are retained below.

## Experiment at a glance

| Question | Data | Fixed target | Metrics |
|---|---|---|---|
| Does fusion preserve useful fruit information? | Public fruit proxy + 262 withheld camera fruit pairs | Reviewed apple/orange/banana boxes | mAP50, mAP50:95, precision, recall |
| Does fusion preserve clean scene structure under noise? | POSTECH public validation + 215 withheld camera nonfruit pairs | No-added-noise POSTECH teacher output | Masked PSNR, SSIM, edge error |

Nineteen fruit reflection cases are separate diagnostics. We report normal, poor-light and synthetic black-RGB conditions, each with original inputs, RGB-only noise, IR-only noise and noise in both inputs. Detection and image quality remain **two separate evaluations**.

## Proposed ML system

![Proposed fusion system](docs/diagrams/proposed_system.svg)

RGB and IR have separate four-scale encoders (16/32/64/128 channels). At each scale, a learned softmax gate combines their features. A decoder predicts a coarse residual; adding it to an HSV-value/IR-guided prior gives the coarse fusion. A 10→24→24→3 convolutional refinement receives RGB, IR, coarse fusion and RGB-minus-coarse. The output keeps the original image dimensions. A bounded four-channel restoration front end and signal-confidence prior stabilize the weak-RGB case.

Training uses POSTECH teacher fidelity: Charbonnier RGB error + 0.2 SSIM loss + 0.3 multiscale edge loss + 0.15 chroma loss, plus configured frozen-YOLO feature/box supervision and optional RGB MSE. The final selected recipe, including any bounded parameter interpolation, is recorded in configs/selected_fusion_recipe.json and docs/ADAPTATION.md. The selected configuration and exact ancestry are in [selected_fusion_recipe.json](configs/selected_fusion_recipe.json). The teacher and detector remain frozen; camera training pixels and eligible fruit boxes adapt the fusion model, while tuning and evaluation blocks remain excluded from gradient updates. The frozen source-family split and its shared-session limits are documented in [ADAPTATION.md](docs/ADAPTATION.md).

Camera refinement combines teacher fidelity, frozen detector supervision and output distillation from fixed public and fruit-focused training parents. The final weights retain 90% of the refined model and 10% of the public initialization. The selected parameter blend is constructed once offline. Deployment runs a single fusion network; it does not average multiple models at inference time.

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
| Normal | IR noise | 96.70 | 100.00 | 100.00 |
| Normal | Both noisy | 98.02 | 100.00 | 100.00 |
| Poor light | Original | 28.50 | 31.82 | 85.59 |
| Poor light | RGB noise | 34.53 | 93.92 | 90.11 |
| Poor light | IR noise | 21.16 | 40.69 | 62.71 |
| Poor light | Both noisy | 39.60 | 86.84 | 95.62 |
| Black RGB | Original | 53.07 | 4.39 | 58.14 |
| Black RGB | RGB noise | 35.92 | 3.51 | 49.10 |
| Black RGB | IR noise | 47.28 | 3.62 | 44.37 |
| Black RGB | Both noisy | 26.02 | 3.54 | 41.57 |


![Camera fruit detection](docs/figures/camera_map50.png)

## Nonfruit denoising/fusion results — withheld camera blocks

Each cell is **PSNR (dB) / SSIM** against the fixed POSTECH pseudo-reference; higher is better. Edge error is reported separately in [the detailed tables](docs/RESULTS.md).

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 41.92 / 0.9911 | 20.31 / 0.8005 | 35.82 / 0.9870 |
| Normal | RGB noise | 39.17 / 0.9898 | 20.17 / 0.7821 | 35.55 / 0.9855 |
| Normal | IR noise | 34.19 / 0.9401 | 20.29 / 0.7942 | 33.03 / 0.9376 |
| Normal | Both noisy | 33.70 / 0.9388 | 20.15 / 0.7722 | 32.82 / 0.9363 |
| Poor light | Original | 51.79 / 0.9969 | 17.31 / 0.5721 | 36.24 / 0.9897 |
| Poor light | RGB noise | 30.09 / 0.9728 | 16.31 / 0.4183 | 35.02 / 0.9810 |
| Poor light | IR noise | 40.18 / 0.9601 | 17.30 / 0.5694 | 34.81 / 0.9420 |
| Poor light | Both noisy | 29.52 / 0.9383 | 16.24 / 0.4031 | 33.93 / 0.9477 |
| Black RGB | Original | 46.25 / 0.9949 | 14.41 / 0.1138 | 38.61 / 0.9818 |
| Black RGB | RGB noise | 22.33 / 0.8421 | 14.32 / 0.0872 | 38.85 / 0.9750 |
| Black RGB | IR noise | 39.61 / 0.9335 | 14.37 / 0.1028 | 36.79 / 0.9409 |
| Black RGB | Both noisy | 22.22 / 0.8017 | 14.32 / 0.0860 | 37.35 / 0.9358 |


![Camera nonfruit SSIM](docs/figures/camera_ssim.png)

[All matched image comparisons and remaining failures](docs/comparisons/README.md).

## Public-dataset results

Public **validation**, reused for model development: 67 Open Images fruit photos with a labeled synthetic IR proxy (201 lighting variants), plus 176 POSTECH nonfruit frames (528 lighting variants). This is not an independent final public test. All three methods and RGB/IR controls use identical inputs and the same frozen detector.

### Fruit detection: mAP50 (%)

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 51.11 | 38.88 | 50.66 |
| Normal | RGB noise | 50.79 | 35.47 | 50.35 |
| Normal | IR noise | 49.45 | 41.58 | 48.69 |
| Normal | Both noisy | 49.69 | 40.52 | 48.40 |
| Poor light | Original | 47.06 | 29.70 | 48.09 |
| Poor light | RGB noise | 39.51 | 17.05 | 42.81 |
| Poor light | IR noise | 47.71 | 30.07 | 47.55 |
| Poor light | Both noisy | 39.85 | 10.25 | 46.69 |
| Black RGB | Original | 37.42 | 1.86 | 37.00 |
| Black RGB | RGB noise | 18.28 | 2.35 | 30.04 |
| Black RGB | IR noise | 32.93 | 2.61 | 36.52 |
| Black RGB | Both noisy | 14.78 | 1.47 | 30.96 |

### Nonfruit quality: PSNR (dB) / SSIM

| Lighting | Corruption | Classical | Original DVN | Proposed |
|---|---|---:|---:|---:|
| Normal | Original | 46.27 / 0.9914 | 26.44 / 0.8484 | 43.58 / 0.9878 |
| Normal | RGB noise | 38.76 / 0.9850 | 24.67 / 0.6833 | 41.65 / 0.9832 |
| Normal | IR noise | 38.90 / 0.9475 | 26.50 / 0.8477 | 38.54 / 0.9522 |
| Normal | Both noisy | 36.06 / 0.9496 | 24.32 / 0.6334 | 37.94 / 0.9532 |
| Poor light | Original | 49.55 / 0.9937 | 24.95 / 0.4699 | 44.51 / 0.9886 |
| Poor light | RGB noise | 35.82 / 0.9723 | 23.30 / 0.0953 | 39.19 / 0.9768 |
| Poor light | IR noise | 41.48 / 0.9560 | 24.76 / 0.4332 | 40.77 / 0.9601 |
| Poor light | Both noisy | 34.76 / 0.9480 | 23.29 / 0.0957 | 38.00 / 0.9604 |
| Black RGB | Original | 50.52 / 0.9934 | 23.34 / 0.1767 | 42.92 / 0.9816 |
| Black RGB | RGB noise | 33.05 / 0.9312 | 23.02 / 0.0860 | 42.93 / 0.9762 |
| Black RGB | IR noise | 41.20 / 0.9500 | 23.13 / 0.1109 | 39.67 / 0.9652 |
| Black RGB | Both noisy | 32.32 / 0.9082 | 23.01 / 0.0815 | 40.87 / 0.9604 |

The proposed public macro mAP50 is 43.15% versus 39.88% classical and 20.99% DVN. Public nonfruit macro quality is 40.88 dB / 0.9705 SSIM. [Adaptation ablation and all controls](docs/RESULTS.md) show tradeoffs; no cross-dataset absolute-score equivalence is assumed.


## Four-method comparisons on our camera images

Each row uses the same coordinates and corruption. Columns are **teacher reference**, **original DVN**, **traditional fusion**, and **proposed ML**. Rows show normal, poor-light, and synthetic black-RGB conditions. Green boxes are recorded fruit annotations; cyan boxes are predictions from the same frozen detector at confidence 0.25. Red boxes mark a wrong class on a localized target (IoU at least 0.5). The dark orange example is a classification failure: the proposed output predicts apple. Its source RGB frame independently confirms orange; labels and predictions remain unchanged. Images are not brightened for display.

### Fruit, no added noise

![Fruit across lighting, original inputs](docs/comparisons/fruit_original_lighting_grid.png)

### Fruit, both inputs noisy

![Fruit across lighting, both sensors noisy](docs/comparisons/fruit_both_noisy_lighting_grid.png)

### Nonfruit, no added noise

![Nonfruit across lighting, original inputs](docs/comparisons/nonfruit_original_lighting_grid.png)

### Nonfruit, both inputs noisy

![Nonfruit across lighting, both sensors noisy](docs/comparisons/nonfruit_both_noisy_lighting_grid.png)

[Full-resolution strips, individual RGB/IR noise cases, PDFs and source/output hashes](docs/comparisons/README.md). These six display sources were fixed before candidate validation. They illustrate behavior and remaining failures; aggregate metrics use the complete evaluation partition.

## Jetson deployment performance

At 640 × 480 on the Jetson Orin Nano Super, the selected model reached **13.68 FPS for nonfruit fusion** and **10.98 FPS for fruit fusion plus the frozen YOLO detector**. Both figures include paired PNG decode and completed host outputs at batch one across five runs of at least 60 seconds. On the standardized evaluation spot check, mAP50 changed +0.020 percentage points relative to the released PyTorch batch-one path. [Jetson results](docs/JETSON_RESULTS.md) · [Deployment and replay](docs/JETSON_DEPLOYMENT.md)

| Method | Fusion-only FPS | Fusion + YOLO FPS | Repeats per workload |
|---|---:|---:|---:|
| Traditional | 8.16 | 5.89 | 3 |
| Original DVN | 1.67 | 1.61 | 3 |
| Proposed ML | 13.68 | 10.98 | 5 |

The 30 FPS proposal target remains unmet. All timed fruit methods use the same compiled frozen detector; acquisition, registration and display are outside this measured replay.

## Additional dark-only fruit experiment

A separate Jetson experiment excludes the 17 dark orange images and retains 50 apple plus 45 banana images. It compares the frozen detector before and after globally suppressing the orange output channel. Values below are mAP50 (%) averaged over four noise cases.

| Method | A: all 112, three classes | B: 95, original outputs | C: same 95, two classes | B → C (pp) |
|---|---:|---:|---:|---:|
| Traditional | 40.73 | 63.55 | 63.55 | -0.001 |
| Original DVN | 3.77 | 6.24 | 8.31 | +2.070 |
| Proposed ML | 48.40 | 76.51 | 76.51 | -0.003 |

The restricted task gives **76.51% mAP50**, **80.76% precision** and **67.37% recall** at confidence 0.25 for the proposed method. B and C have identical operating detections on all 380 retained source/noise observations. The large A-to-B change reflects the different population and class averaging; it does not mean the excluded oranges were correctly classified. Original dark inputs localize all 17 oranges, but label 14 as apple.

![Dark apple/banana four-method comparison](docs/dark_ablation/retained_both_noisy.png)

Median Jetson fusion-plus-YOLO throughput is **11.04 FPS** for both output modes on this retained-dark 640×480 workload. [Full results, source audit, confusion matrix, timing and replay](docs/DARK_CLASS_ABLATION.md). The original three-class tables and normal/poor-light tasks remain unchanged.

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

The detection gain is task-specific: supplementary fruit teacher-reference PSNR decreased by 0.83 dB against the prior release. The prespecified image-quality track uses nonfruit scenes; its tradeoffs are reported separately. See the [paired diagnostic](docs/RESULTS.md#supplementary-fruit-image-fidelity-diagnostic).

POSTECH outputs are model-generated pseudo-references, not measured clean ground truth. The teacher and classical comparator share related operations, which can favor classical fusion in image-similarity scores. Synthetic black RGB cannot recover measured color. Poor-light metadata distinguishes captured conditions from synthetic dimming. The OV2710 is IR-sensitive; spectral isolation is unverified, so its images are not claimed to be NIR-only measurements.

The release retains 788 independently verified pairs, 992 screened pairs and 656 synthetic-condition pairs. Fruit boxes are model-assisted and visually reviewed, not human-certified. Crop variants are correlated. Camera adaptation uses 1,399 training pairs, 391 tuning pairs and 477 evaluation pairs, with 169 boundary/diagnostic exclusions. Original broad leakage groups overlap these temporal partitions: this measures within-session adaptation, not unseen-scene generalization. Public validation and the camera benchmark were reused during development; neither is a new blind test. Full-v11 descriptive scores include training/tuning rows and are labeled separately. Jetson throughput is measured separately on standardized 640×480 replay inputs; it is not native-resolution detection accuracy or physical camera-to-display latency. No new power-efficiency measurement is claimed. Regressions are retained in the result tables.

## Attribution

[POSTECH RGB–NIR dataset and fusion](https://divisonofficer.github.io/project_page_Pixel_aligned_RGB_NIR_Stereo/) · [Open Images](https://storage.googleapis.com/openimages/web/download_v6.html) · [third-party notices and citations](THIRD_PARTY_NOTICES.md). The repository's existing Apache-2.0 license is preserved; third-party data, weights and code retain their own terms and attribution.

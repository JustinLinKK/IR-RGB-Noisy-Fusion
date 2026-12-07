# Dark-only fruit class ablation on Jetson

This supplementary experiment asks whether apple/orange confusion limits detection when RGB has no scene signal. It removes the smaller orange class only from a separate dark fruit task and evaluates the unchanged best fusion checkpoint and frozen detector on the Jetson. The primary three-class benchmark remains separate.

## Check the input and ground truth

The original gallery target is an orange according to the capture metadata and original visible-camera image. The raw IR crop matches the release exactly at all 38,752 pixels. The proposed detector localizes that fruit but predicts apple in every displayed noise case. The updated original gallery highlights wrong-class boxes in red; its target label, model predictions, fused pixels and benchmark scores are unchanged.

![Original source evidence](dark_ablation/source_audit/dark_source_evidence.png)

[Source audit, crop coordinates and predictions](dark_ablation/source_audit/README.md). The evidence RGB was captured in bright light; the benchmark RGB input is synthetic all-zero. The visible evidence crop is not fed to the detector in this experiment. The annotations are model-assisted and have not been human-certified.

## Controlled comparisons

The existing withheld camera partition contains 112 dark fruit images: 50 apple, 17 orange and 45 banana, across 56 source groups. Removing orange leaves 95 images across 48 groups. These include correlated crop variants. Each source is replayed under original inputs, RGB-only noise, IR-only noise and both noisy. Normal and poor-light records are outside this experiment.

| Arm | Images per noise case | Allowed predictions | Purpose |
|---|---:|---|---|
| A | 112 | Apple, orange, banana | Original dark task on this Jetson |
| B | 95 | Apple, orange, banana | Remove orange images; retain original outputs |
| C | 95 | Apple, banana | Same B inputs; suppress orange before argmax/NMS |

The channel mask is fixed globally. It does not use the current image's ground truth, relabel oranges, renormalize scores or train new weights. Class IDs remain apple=0 and banana=2. B and C share one detector forward pass and the same fused image. Native-size fusion uses the released mixed-precision path and frozen PyTorch FP16 detector, with square 640-pixel letterboxing, confidence floor 0.001 and class-aware NMS IoU 0.7. Operating precision/recall use confidence 0.25 and IoU 0.5.

All 448 device-generated RGB/IR input pairs match the prior frozen benchmark pixel hashes. The same clean POSTECH reference is reused across noise cases as an auxiliary control. Device arithmetic and batch size can produce different outputs from the workstation; arm A reports actual Jetson measurements.

## Detection results

mAP50 in percent, averaged equally over four noise cases. A → B changes the image population and the supported classes in the mAP average. Only B → C measures the output restriction on identical inputs.

| Method | A: all 112, three classes | B: 95, original outputs | C: same 95, two classes | B → C (pp) |
|---|---:|---:|---:|---:|
| Traditional | 40.73 | 63.55 | 63.55 | -0.001 |
| Original DVN | 3.77 | 6.24 | 8.31 | +2.070 |
| Proposed ML | 48.40 | 76.51 | 76.51 | -0.003 |

![Dark class ablation](dark_ablation/map50_ablation.png)

The proposed method changes from 48.40% on the full dark task to 76.51% after excluding orange images. Restricting outputs then changes it by -0.003 percentage points. At confidence 0.25, its B and C detection lists—including box coordinates and scores—are identical on all 380 retained source/noise observations. The dominant effect is the difficult orange population and class averaging, rather than competition from the orange output on the retained images.

### Restricted apple/banana task by noise case

| Condition | Traditional mAP50 | DVN mAP50 | Proposed mAP50 | Proposed mAP50:95 | Proposed precision | Proposed recall |
|---|---:|---:|---:|---:|---:|---:|
| original | 79.71 | 9.15 | 81.09 | 50.47 | 77.42 | 75.79 |
| rgb noisy | 61.31 | 7.72 | 77.42 | 48.04 | 76.47 | 68.42 |
| ir noisy | 68.97 | 8.28 | 75.02 | 42.00 | 89.39 | 62.11 |
| both noisy | 44.21 | 8.07 | 72.50 | 40.33 | 82.19 | 63.16 |

The proposed method gives **256 TP, 61 FP and 124 FN across 380 observations; precision 80.76%, recall 67.37%**. These counts pool four perturbations of 95 images. Pooled AP50 is 75.00%, distinct from the equal-noise mean above. Mean per-case mAP50:95 is 45.21%.

### Localization versus classification

For the unmodified proposed pipeline on original dark inputs, the confusion matrix below uses score-ranked, class-independent one-to-one matching at IoU 0.5 and confidence 0.25. A wrong class can therefore count as a localized fruit, while class-aware detection correctly scores it as an error.

| Ground truth | Predicted apple | Predicted orange | Predicted banana | Missed |
|---|---:|---:|---:|---:|
| apple | 47 | 0 | 0 | 3 |
| orange | 14 | 3 | 0 | 0 |
| banana | 2 | 0 | 25 | 18 |

All 17 original dark oranges are localized: 14 receive apple and three receive orange. Across four noise cases, 63 of the 68 orange observations receive apple, three receive orange and two are missed. This demonstrates confusion in this cohort; it does not prove that every apple and orange is intrinsically indistinguishable in IR.

### Auxiliary controls

The IR-only control follows the same IR corruption. The teacher control always uses the fixed clean pseudo-reference, so it is not a method evaluated on noisy inputs. The following values are mean per-case mAP50 (%).

| Control | Full task A | Retained task B | Restricted task C |
|---|---:|---:|---:|
| IR-only control | 41.84 | 57.86 | 58.61 |
| Clean teacher control | 52.67 | 81.78 | 81.78 |

## Matched examples for the restricted task

The apple and banana sources were selected before inference by sorting SHA-256(`dark-ablation-gallery-v1|ID`) within each retained class. They were not selected for detector correctness. The teacher column carries unchanged GT; method columns show actual restricted-head predictions at confidence 0.25. All views share native coordinates. No display brightening or generated image replacement is applied.

![Restricted task, original inputs](dark_ablation/retained_original.png)

![Restricted task, both noisy](dark_ablation/retained_both_noisy.png)

[RGB-noise examples](dark_ablation/retained_rgb_noisy.png) · [IR-noise examples](dark_ablation/retained_ir_noisy.png) · [Source/output/box ledger](dark_ablation/gallery_index.json)

## Jetson processing speed

This separate workload uses the 95 retained images under four noise cases, fitted to 640×480, with the selected TensorRT fusion engine and frozen detector engine. Each mode has three post-warm-up runs lasting at least 60 seconds; a run finishes complete 380-frame cycles. CPU lookahead, PNG decode from RAM, transfers, fusion, YOLO, NMS and completed host output are included. Acquisition, disk reading, registration, display and encoding are excluded. These dark-only numbers use a different population from the primary mixed-light FPS table.

| Detector outputs | Median run FPS | Run range | Median run p50 latency (ms) | Median run p95 latency (ms) |
|---|---:|---:|---:|---:|
| Original three classes | 11.04 | 11.03–11.04 | 181.08 | 181.73 |
| Apple/banana restriction | 11.04 | 11.04–11.05 | 181.02 | 181.69 |

The full detector network runs in both modes. Masking one output channel is a task restriction, not model pruning or retraining. Small run-to-run FPS differences should not be claimed as a speed optimization.

## Reproduction and interpretation

[Run the study and rescore saved records](../jetson/dark_ablation/README.md). [Metrics](../results/dark_ablation/metrics.json), [CSV](../results/dark_ablation/tables.csv), [paired outputs](../results/dark_ablation/paired_output_changes.json), [protocol](../results/dark_ablation/protocol.json) and [native receipt](../results/dark_ablation/native_receipt.json) bind results to the images, models and executed code. Use `python scripts/report_dark_ablation.py` to regenerate this report and chart, and `python scripts/render_dark_ablation.py` for the figures.

Orange is the smallest dark class: 17 images versus 75 apple and 165 banana across v11. All dark orange images fall in evaluation, with none in camera adaptation training or tuning. This is a coverage limitation, not proof of a universal sensor limitation. The detector remains the same public-data-trained model. The study uses previously examined, within-session evaluation blocks and correlated crops; it is a supplementary diagnostic, not a fresh blind test. Black RGB is synthetic, and the OV2710's spectral isolation remains unverified. The v11 ZIP, ground truth, best fusion checkpoint and main normal/poor-light/three-class results remain unchanged.

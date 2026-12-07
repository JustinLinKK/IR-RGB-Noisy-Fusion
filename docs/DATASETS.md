# Dataset and annotation protocol

## Public fusion training

The release distributes the exact derived cache used for training and public checkpoint selection: **13,382 train items and 729 validation items**. Their underlying sources are 5,053/176 POSTECH frames and 1,092/67 Open Images fruit photographs. POSTECH groups are split by recording; Open Images groups by original photograph. Every lighting or crop variant stays with its source. No captured v11 image or box is used here.

A cache item contains a uint8 `pixels` array with seven channels: RGB, one-channel IR, and RGB teacher fusion. Training samples noise during loading. Five logical images—clean RGB, noisy RGB, clean IR, noisy IR, teacher fusion—produce four paired input conditions. Stored clean means **without added synthetic corruption**, not a bright or noise-free physical sensor measurement. Dim inputs and zeroed RGB remain dim/black when the target is generated. Training randomizes dim exposure and selected IR gain/gamma; validation uses fixed recorded parameters.

POSTECH supplies captured RGB/NIR pairs. Open Images supplies RGB photographs and human fruit boxes; its IR channel is a **grayscale-derived proxy**, not a sensor capture. Entire images containing lemon boxes are excluded from the three-class fusion cache. Public validation uses the same fixed seeds and teacher adapter for each method. The raw cache manifest and every NPZ hash remain intact; absolute historical paths are provenance only and portable code resolves `samples/<key>.npz` locally.

## Public detector training

The detector corpus has 1,505 original training photos, 1,505 grayscale training variants and 124 original validation photos. It comes from Open Images V6's official training/validation splits, with seed 253 and a maximum of 400 selected training IDs per fruit class. Group-of target boxes are excluded. Labels and per-image author/license/landing-page metadata are retained in the public detector archive.

YOLO11m was selected on public validation, originally with apple/orange/banana/lemon. The lemon output channels were removed without changing the retained box or class-score parameters. The final detector classes are 0 apple, 1 orange, 2 banana. Public validation contains only 11 banana boxes, so per-class estimates have substantial uncertainty. All fusion methods use the same supplied detector, including original DVN and classical fusion.

## Captured v11 and the adaptation split

| Content | Normal | Poor light | Synthetic black RGB | Total |
|---|---:|---:|---:|---:|
| Fruit | 811 | 181 | 257 | 1,249 |
| Nonfruit | 776 | 212 | 199 | 1,187 |

The primary fruit score uses **1,230 pairs**; 19 reflection cases are separate diagnostics. The main black-RGB fruit subset has 238 pairs. Lemon's 254 labeled images were excluded, rather than relabeled as negatives. The retained fruit counts including diagnostics are apple 461, orange 427 and banana 361.

Capture configuration and calibration versions determine the initial maps, including the older hybrid lens model. Pairing uses timestamps/sequence evidence and motion checks; host arrival timestamps are not claimed to be exposure synchronization. Clip-specific registration, valid overlap, subject quality and useful crops determine retained pairs. Native dimensions match within a pair. Source IDs, image hashes, calibration records, transforms, crop relationships and decisions are preserved. Compressed camera AVI is not sensor RAW.

Quality categories remain **788 independently verified**, **992 screened**, and **656 synthetic-condition** pairs. The entire release is not described as a strict calibration-verified core. Poor light includes both captured settings and labeled brightness reduction of plausible scenes. No-light examples pair useful captured IR with constant-zero RGB; some use grouped wider/tighter crops. Their RGB provides no independent geometry evidence, and no measured lux is inferred. OV2710 sensitivity includes IR, but spectral isolation is unverified.

## References and fruit boxes

The nonfruit target is a fixed, no-added-noise POSTECH HSVNet pseudo-reference. The single-pair adapter duplicates the same RGB/IR pair, runs FP32, resets cached padding, pads right/bottom to multiples of 32 and crops back to native size. Duplication accommodates the published global branch; it does not recreate a stereo pair. Target PNG quantization and teacher weight hashes are fixed across every corruption case.

Fruit detection uses reviewed bounding boxes, not image-similarity metrics. Boxes were model-assisted and visually checked on teacher fusion/source views; they are not human-certified annotations. The protocol preserves ignored regions and separate reflection diagnostics. `annotations.jsonl`, COCO annotations and YOLO labels agree on the three-class task. All 1,249 retained fruit images and 1,187 nonfruit images remain in the packaged validation dataset.

## Storage and provenance

After extraction, `data/v11/pairs.jsonl` resolves RGB, IR, masks and references relative to `data/v11`. Calibration and registration evidence live under its `provenance/`. The relocation certificate proves that final packaging changed paths without changing image pixels or annotations. Legacy filenames and original machine paths inside audit records are historical evidence, not runtime dependencies. Historical dataset README links are superseded by this document and the root release README.

`datasets/archives.json` lists ZIP shards and hashes; `datasets/files.jsonl` binds every extracted file. Public image attributions remain inside their archives. Dataset content is unchanged by repository packaging. The teacher/reference construction can favor a classical method with related operations; PSNR/SSIM are agreement scores, not proof of physical radiometric accuracy. Reused camera data and correlated crops do not constitute a new independent blind test.

The Git LFS validation archive includes every active pair, mask, reference and label. Large intermediate dense-registration arrays and a retired-release metadata ZIP are kept in the original local archival package; they are not runtime inputs to the published ML experiments. `datasets/omitted_curation_audit.jsonl` lists their exact source hashes and omission reasons. Calibration/registration records and the active v11 manifest remain unchanged.

## Camera adaptation experiment

The source v11 dataset is immutable. A separate `configs/camera_split.jsonl` assigns related source frames to blocked within-session partitions. Camera IR sequence IDs, augmentation-family links, source-pair links and identical IR hashes are unioned before splitting. Every recording is ordered by sensor sequence; boundaries are at 60% and 80% of its unique source positions, with five sensor-sequence counts excluded on each side. All members of a source family remain together. Reflection diagnostics are excluded from fitting, tuning and headline evaluation. The buffer is a sequence-count gap, not a claim about exposure synchronization or a long independent temporal gap.

| Partition | Fruit | Nonfruit | Total | Role |
|---|---:|---:|---:|---|
| Train | 675 | 724 | 1,399 | Gradient updates, mixed with public replay |
| Tune | 180 | 211 | 391 | Checkpoint selection only |
| Evaluation | 262 | 215 | 477 | Report after selection is frozen |
| Boundary / diagnostics | 132 | 37 | 169 | Excluded from adaptation headline metrics |

This is a **within-session adaptation benchmark**. There are only three broad original leakage groups and the same rooms/specimens can occur across the temporal partitions. Those original groups are preserved in the split manifest and are explicitly shared; do not describe this as scene-, specimen- or session-disjoint. Full v11 was examined during earlier development, so these withheld adaptation blocks are not a fresh blind test. No evaluation-block metric selects the new candidate. Public-validation retention gates check for forgetting.

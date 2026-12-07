# Reproduce the released experiments

The release includes one proposed fusion checkpoint, all fixed comparison/teacher/detector weights, public derived training data, captured v11 data, and frozen per-pair predictions. The commands below replay the published evaluations. Fresh training is supported separately; it does not overwrite the release or claim byte-identical reconstruction of every historical initializer.

## 1. Retrieve and verify assets

```bash
git lfs install
git clone https://github.com/JustinLinKK/IR-RGB-Noisy-Fusion.git
cd IR-RGB-Noisy-Fusion
git lfs pull
python scripts/unpack_assets.py --groups validation_v11 public_fusion public_detector
python scripts/unpack_results.py
```

Use Linux/WSL and enough free space for Git LFS objects, ZIPs, extracted images and outputs. Each dataset ZIP is below 1.8 GB and independently extractable. The unpacker checks SHA-256, member paths, CRC and extracted file hashes; rerunning resumes matching files. `datasets/archives.json` and `datasets/files.jsonl` bind every distributed dataset file. An LFS pointer beginning with `version https://git-lfs.github.com/spec/v1` means the payload still needs `git lfs pull`.

## 2. Install the tested runtime

Python 3.11, Linux/WSL and an RTX 5090 were used for the release. CPU is supported for single-pair proposed inference and for re-scoring.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install numpy==1.26.4 opencv-python==4.11.0.86 Pillow==12.3.0 scipy==1.15.3 ultralytics==8.4.211
pip install -e .
python scripts/verify_release.py
```

Exact installed versions are in `requirements-tested.txt`. Use a CUDA wheel supported by your GPU/driver when changing hardware; floating-point outputs can differ. Fusion/detection use FP16, deterministic cuDNN and disabled TF32. Teacher generation is FP32. Fixed float-valued corruption seeds are part of the benchmark.

## 3. Re-score the frozen results on CPU

```bash
# Main camera table: 477 withheld temporal-block pairs.
python -m ir_fusion_denoise.score --results results/frozen/own_results --partition evaluation --output runs/camera_scores
python scripts/compare_scores.py results/frozen/camera_scores runs/camera_scores

# Public table: 729 validation items, with four corruption cases each.
python -m ir_fusion_denoise.score --domain public --results results/frozen/public_results --output runs/public_scores
python scripts/compare_scores.py results/frozen/public_scores runs/public_scores

# Descriptive full-v11 table. This includes camera training/tuning images.
python -m ir_fusion_denoise.score --results results/frozen/own_results --partition all --output runs/full_v11_scores
python scripts/compare_scores.py results/frozen/full_v11_scores runs/full_v11_scores

# Ablation: proposed architecture without camera adaptation.
python -m ir_fusion_denoise.score --results results/frozen/ablation_own --partition evaluation --output runs/ablation_scores
python scripts/compare_scores.py results/frozen/ablation_scores runs/ablation_scores
```

The main camera populations are **262 fruit and 215 nonfruit pairs**. Normal/poor/black fruit counts are 128/22/112; nonfruit counts are 170/18/27. The full dataset retains 1,230 main fruit images, 19 reflection diagnostics and 1,187 nonfruit images. Public fruit uses 67 Open Images photographs with normal/dim/black variants and a synthetic grayscale IR proxy; public nonfruit uses 176 POSTECH validation frames with those lighting variants. Detection and quality remain separate. Missing class support is explicit in per-class outputs.

## 4. Replay fusion and detection on GPU

```bash
# Full camera inference; then score only the withheld adaptation blocks.
python -m ir_fusion_denoise.evaluate --domain own --output runs/camera_inference
python -m ir_fusion_denoise.score --results runs/camera_inference/own_results --partition evaluation --output runs/camera_replay_scores
python scripts/compare_scores.py results/frozen/camera_scores runs/camera_replay_scores

# Public inference and scores.
python -m ir_fusion_denoise.evaluate --domain public --output runs/public_inference
python -m ir_fusion_denoise.score --domain public --results runs/public_inference/public_results --output runs/public_replay_scores
python scripts/compare_scores.py results/frozen/public_scores runs/public_replay_scores
```

For a smaller camera run, use `--partition evaluation`. Use `--limit 3` or `--ids ID1 ID2` for a smoke check; a partial run is not a complete benchmark. The scorer requires all IDs in the requested partition. On the tested environment, add `--expected-results results/frozen/own_results` (or `public_results`) to demand exact per-record parity. Atomic per-pair writes allow safe resumption; changed assets, split or noise bindings are rejected.

Every method sees identical original / RGB-noisy / IR-noisy / both-noisy inputs. Comparators are proposed fusion, classical fusion and original DVN. Matched RGB-only and IR-only controls show behavior without fusion. A clean-input teacher reference is an additional diagnostic. The frozen detector has classes apple/orange/banana, square letterbox size 640, confidence 0.001, NMS IoU 0.7, FP16 and padded batch size 8. Precision/recall use confidence 0.25; AP integrates ranked detections. Camera quality excludes invalid support and uses fully valid 7×7 SSIM windows. Public quality retains the public evaluator's unmasked convention. Do not compare absolute scores across different reference/mask conventions as though they were the same population.

## 5. Run one image pair

```bash
python -m ir_fusion_denoise.predict --rgb RGB.png --ir IR.png --output fused.png
python -m ir_fusion_denoise.predict --rgb RGB.png --ir IR.png --output fused.png --device cpu
```

RGB and grayscale IR must already share coordinates and dimensions. The model preserves native size and crops internal padding. Default weights are `assets/weights/proposed.pt`.

## 6. Train a new public initialization

```bash
export IRF_PUBLIC_CACHE="$PWD/data/public/fusion"
export IRF_TRAIN_OUTPUT="$PWD/runs/new_public_training"
python -m training.train --config configs/train_public.json --initialize scratch
# To resume the same run:
python -m training.train --config configs/train_public.json --initialize scratch --resume
```

This is a new run with the released architecture, data and losses. Select an initializer using its public-validation history. The historical public study and all selection gates/scores are in `provenance/`; earlier fusion checkpoints are intentionally not distributed as competing release models. Consequently, new scratch training is not claimed to regenerate the historical best checkpoint byte-for-byte. The supplied final weights and frozen predictions are the exact evaluation-replay path.

The public loader samples by source/category/recording and fruit class/lighting, transforms boxes with patches, and injects deterministic index-based noise. Its seven-channel NPZs store RGB(3), IR(1) and teacher fusion(3). Historical absolute cache paths are audit fields; runtime paths resolve locally by sample key. Public train/validation source groups are disjoint. Finite-gradient checks, AMP overflow backoff, gradient clipping and atomic checkpoints are implemented.

## 7. Adapt the proposed model on camera training blocks

```bash
export IRF_ADAPT_OUTPUT="$PWD/runs/new_camera_adaptation"
# Use a public checkpoint from step 6. This example path must exist.
python -m camera_training.prepare --initialize runs/new_public_training/step_024000.pt
python -m camera_training.worker camera_detail
python -m camera_training.worker camera_full
python -m camera_training.worker camera_task
python -m camera_training.worker camera_fidelity
python -m camera_training.select
```

The four worker commands are independent and may run concurrently when GPU memory permits. The measured overnight run used approximately 13 GB total GPU memory for the first three concurrent jobs, then ran a fidelity-focused candidate with extra masked RGB MSE. The preparation command verifies source hashes and builds a cache containing only the 1,399 camera training pairs. Selection uses the 391 tuning pairs plus public retention metrics. It never reads the 477 evaluation-block scores. A predeclared bounded weight-interpolation fallback is tried only if no trained candidate passes all gates. The teacher, detector, DVN and classical parameters remain unchanged.

`configs/camera_study.json`, `camera_split.jsonl` and `camera_split_audit.json` define the experiment. Source frames, crop variants and synthetic siblings remain together; short sequence gaps separate temporal blocks. **Original scenes/specimens are shared across partitions.** This is within-session adaptation, not independent scene generalization or a new blind test. The complete camera benchmark was examined earlier in development. Full-v11 descriptive scores include fitted/tuning samples and must not replace the withheld-block result.

The selected new checkpoint path is recorded in `$IRF_ADAPT_OUTPUT/results/selection.json`. Evaluate it without modifying the release using:

```bash
python -m ir_fusion_denoise.evaluate --checkpoint PATH_TO_NEW_SELECTED_CHECKPOINT --partition evaluation --output runs/new_model_camera
python -m ir_fusion_denoise.score --results runs/new_model_camera/own_results --partition evaluation --output runs/new_model_scores
```

For a one-update smoke run, prepare a **different** output directory with `--steps 1`. Initializing from the released `assets/weights/proposed.pt` is also supported as a new fine-tuning experiment, not a replay of the original public-to-camera trajectory. No training command automatically replaces released weights.

## 8. Train the public fruit detector

```bash
python -m training.detector --output runs/new_detector --device 0
```

The original recipe uses Open Images train/validation splits, RGB plus grayscale training copies, supplied YOLO11m initialization, at most 40 epochs, public-validation selection, seed 253 and recorded AdamW/augmentation settings. It trains four classes and then removes lemon channels while preserving retained box/class-score parameters. Camera pixels/boxes never train or select this detector. The supplied frozen three-class checkpoint is identical for all published fusion comparisons. A newly trained detector is a new experiment and must be shared by all comparators.

<a id="inspect-five-image-samples"></a>

## 9. Regenerate teacher references and inspect the five-image construction

```bash
python scripts/generate_reference.py --rgb RGB.png --ir IR.png --output teacher.png
python scripts/export_five_images.py --source v11 --id PAIR_ID --output runs/five_images
python scripts/export_five_images.py --source public --id PUBLIC_SAMPLE_ID --output runs/public_five_images
```

Teacher inputs retain their stored lighting: dim remains dim, black remains black. The adapter duplicates the same pair into a batch of two, resets cached padding, pads right/bottom to multiples of 32 and crops to native size; this accommodates the upstream global branch and does not fabricate a stereo capture. All four corruption cases use the same fixed pseudo-reference.

Each sample has five logical images: clean RGB, noisy RGB, clean IR, noisy IR and teacher fusion. They form **four input pairs**, not five independent pairs. Display PNGs quantize noisy floats for inspection; benchmark inference uses the unquantized corruption arrays. POSTECH targets are model-generated pseudo-references, not physical clean ground truth. Fruit boxes, validity masks, synthetic-condition labels, spectral limitations and correlated source families remain part of the experiment.

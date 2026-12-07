# Replay the selected RGB–IR fusion model

For exact evaluation, run the shipped checkpoint through the camera and public evaluation commands in [REPRODUCE.md](REPRODUCE.md). The frozen detector, noise realizations and split manifest are shared by all methods.

## Train the selected recipe from the distributed data

Unpack the validation and public datasets and install the tested environment as described in [REPRODUCE.md](REPRODUCE.md). Run the following commands from the repository root on Linux or WSL. Each command writes under `runs/`.

```bash
export IRF_PUBLIC_CACHE="$PWD/data/public/fusion"
export IRF_TRAIN_OUTPUT="$PWD/runs/selected_public_parent"
python -m training.train --config configs/train_public.json --initialize scratch
export IRF_ADAPT_OUTPUT="$PWD/runs/selected_camera_parents"
python -m camera_training.prepare --initialize "$IRF_TRAIN_OUTPUT/step_008000.pt"
python -m camera_training.worker camera_detail
python -m camera_training.worker camera_task
python -m camera_training.selected_recipe --camera-run "$IRF_ADAPT_OUTPUT" --public-cache "$IRF_PUBLIC_CACHE" --output "$PWD/runs/selected_replay"
```

The public initialization uses the 8,000-update checkpoint from the 24,000-step cosine schedule. Camera preparation verifies source pixels and builds the 1,399-pair training cache. The commands above generate every parent checkpoint needed by the selected recipe locally.

The historical public initializer was warm-started in an earlier study. Fresh public training starts from scratch and can yield different weights. The replay reports a canonical model-tensor digest for each parent and output alongside its historical digest. The distributed final checkpoint and frozen predictions provide exact evaluation replay.

## Inspect the selected training ancestry

`configs/selected_fusion_recipe.json` lists each required training or interpolation operation, training horizon, retained update number, initialization, frozen supervision networks, tensor digest and checkpoint SHA-256. Use the existing camera parent directory to verify its hashes and print the recorded recipe.

```bash
python -m camera_training.selected_recipe --camera-run "$IRF_ADAPT_OUTPUT" --public-cache "$IRF_PUBLIC_CACHE" --output "$PWD/runs/selected_replay" --inspect
```

## Selection history

The 2,000-update trained parent gained camera tuning AP and narrowly missed the public PSNR gate. After observing that tuning result, the study added exactly two blends with 80% and 90% trained weight. This adaptive amendment preceded camera evaluation. The same camera and public gates and ranking applied to all candidates. The 477 evaluation-block pairs were scored after checkpoint selection.

## Selected optimization

The selected model retains update 2,000 from a 9,000-update cosine learning-rate schedule. AdamW begins at 2e-05 with weight decay 0.00001. Each batch contains 8 crops of 224 × 224 pixels. The camera sampling probability is 65% and the fruit sampling probability is 55%.

The baseline objective combines robust pixel error, luminance SSIM, multiscale edges, chroma, frozen features and a frozen three-class box loss weighted by 0.014. Masked RGB MSE adds weights 65 on public samples and 35 on camera samples without eligible fruit-box supervision. Eligible camera fruit uses weight 2. Public samples also match the fixed public initializer with weight 110. Camera fruit with complete box supervision matches the fixed task parent with weight 35. The inference graph contains one fusion network.

## Selected weight interpolation

Each floating-point fusion tensor uses 10% from the left parent and 90% from the right parent. The recipe names both parents and records their SHA-256 digests. Integer buffers come from the left parent. The resulting state loads into a single signal-aware fusion network.

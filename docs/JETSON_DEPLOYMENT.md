# Jetson deployment and timing

The Jetson benchmark reports completed batch-one frames per second for two workloads. A nonfruit frame ends when its clipped fused RGB float32 image is available on the CPU. A fruit frame ends when the CPU has every post-NMS box, score and class from the frozen fruit detector. Every fruit frame runs both fusion and detection.

![The CPU prepares the next pair while the GPU processes fusion and fruit detection](diagrams/jetson_pipeline.svg)

## Inputs and timing

The timing set uses the v11 camera tuning partition. Within each available content, lighting and primary-fruit-class stratum, the preparation script sorts pairs by a fixed SHA-256 key and takes up to three. This yields 9 nonfruit pairs and 21 fruit pairs. Each pair appears under the four release conditions of original, RGB noisy, IR noisy and both noisy. Fruit and nonfruit replays use different content. The within-fruit stage measurements isolate detector costs. All fruit annotations and ignore regions are retained. There is no dark-orange fruit stratum in this tuning partition. The evaluation spot check uses 9 nonfruit and 24 fruit pairs from the evaluation partition. The frozen release tables cover the full datasets.

For the 640 × 480 speed comparison, the preparation step fits each native RGB and NIR pair into the same 640 × 480 frame, preserving the aspect ratio and zero-padding both modalities. Corruption uses the release profile and seeds before the fit. The release corruption function rounds to the 8-bit intensity lattice and returns float32. Across all 132 native evaluation-subset cases, replaying the PNGs reproduced both normalized sensor arrays byte-for-byte against the archived input hashes. The detector receives the complete fused frame at 640 × 640 with square letterboxing. Native quality replay keeps the original crop size. The speed numbers characterize the standardized input geometry.

Each timed run starts with losslessly compressed PNG pairs already in RAM. It charges OpenCV decode, color ordering, float32 normalization, input layout and device transfers, fusion, clipping and the workload's CPU output. Fruit timing also charges conversion to detector input, inference, class-aware NMS and host output. The frozen YOLO11m uses 640 × 640 FP16, confidence 0.001 and NMS IoU 0.7. PyTorch and OpenCV each use two CPU threads. The released deterministic cuDNN settings and disabled TF32 settings are retained. The output retains the three released classes and the detector's complete result list. Disk and camera acquisition, registration, synthetic noise generation, preparation of the standardized PNGs, display, PNG output encoding and model loading occur outside the timed region.

The serial runner finishes one pair before starting the next. The overlapped runner gives one CPU worker the next pair to decode and normalize while the current pair is in flight. Fusion and detection execute in order on one CUDA stream. A bounded one-frame lookahead preserves order, uses backpressure and drains each complete replay cycle. FPS is total completed frames divided by total wall time across repeats. Each run finishes complete cycles so every method sees identical sample proportions. Latency p50/p95 measures admission to synchronized output and includes waiting behind the prior frame. A queued frame can have higher latency at a higher output rate. Processing latency is measured from replay admission; camera exposure timing, physical frame drops and display delay require a live capture run.

## Hardware and protocol provenance

Measurements use an NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super with 7.4 GiB RAM, six Cortex-A78AE CPU cores, L4T R36.5.0, Linux 5.15.185-tegra, CUDA 12.6, PyTorch 2.8.0, torchvision 0.23.0, cuDNN 9.3, TensorRT 10.3, Ultralytics 8.4.211, OpenCV 4.11.0, NumPy 1.26.4 and Pillow 12.3.0. The board was already in MAXN_SUPER mode 2. The CPU governor was schedutil. The GPU governor reported nvhost_podgov with a configured range of 306–1020 MHz. Temperature, GPU utilization and board telemetry are logged every second in each run. Hardware evidence is in `results/jetson/hardware.json`.

The original ECE 253 project archive records the target as “640 × 480 video at 30 frames/s” in `progress_presentation/references/proposal.txt`, line 74. Its systems-ablation and latency/energy paragraphs, lines 254–282, specify “five post-warm-up runs of at least 60 s per configuration,” varied run order, p50/p95 and sustained FPS. The final proposed system receives five such runs on each workload. Classical and DVN each receive three runs per workload. The proposal sets tolerance limits of 0.5 mAP50 percentage points, 0.2 dB PSNR and 0.005 SSIM loss against a selected FP32 reference. The existing project's `configs/deployment_selection.json` calls for a mean speed gain of at least 5% and improvement in every repeat. Native quality checks use the released PyTorch FP16 detector. Standardized comparisons evaluate FP32 fusion and release mixed precision with the stock detector, then the selected compiled fusion and FP16 detector on the same inputs. A separate result runs compiled fusion with the stock detector to isolate the detector conversion. Separate batch checks compare one image to an eight-image batch of the same fused pixels.

The frozen POSTECH teacher supplies offline reference targets. Running it is outside both FPS workloads. The native v11 pairs are already registered, cropped and validated. Acquisition and registration are separate costs.

## Prepare the Jetson environment

L4T 36.5.0 corresponds to JetPack 6.2.2. That stack provides Ubuntu 22.04, CUDA 12.6, cuDNN 9.3 and TensorRT 10.3 for Orin. On a configured board, check `head -1 /etc/nv_tegra_release` and `dpkg-query -W nvidia-l4t-core libnvinfer10 python3-libnvinfer`. The measured environment used Python 3.10 and the JetPack TensorRT Python bindings. [NVIDIA JetPack 6.2.2](https://developer.nvidia.com/embedded/jetpack-sdk-622)

Use an existing environment with Jetson CUDA-enabled PyTorch 2.8.0 and torchvision 0.23.0, or create a virtual environment with access to the board's packaged TensorRT bindings. Obtain a pair of compatible Linux aarch64 wheels built for this JetPack, CUDA and Python combination. NVIDIA's guide describes choosing a JetPack-specific PyTorch build. The torchvision compatibility table pairs 0.23 with PyTorch 2.8. [NVIDIA PyTorch installation guide](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) · [torchvision compatibility](https://github.com/pytorch/vision#installation)

```bash
# Fresh environment on a JetPack-configured board
python3 -m venv --system-site-packages .venv-jetson
. .venv-jetson/bin/activate
# Set both variables to the compatible Jetson wheel files you downloaded.
python -m pip install "${TORCH_WHEEL:?set TORCH_WHEEL}" "${TORCHVISION_WHEEL:?set TORCHVISION_WHEEL}"

# Pin the installed CUDA framework while resolving the remaining dependencies.
python -c "from importlib.metadata import version; print('torch=='+version('torch')); print('torchvision=='+version('torchvision'))" > jetson-torch-constraints.txt
python -m pip install -c jetson-torch-constraints.txt \
  numpy==1.26.4 opencv-python==4.11.0.86 Pillow==12.3.0 \
  ultralytics==8.4.211 onnx==1.21.0
python jetson/check_environment.py
```

The check runs two overlapping boxes through `torchvision.ops.nms` on CUDA, checks the retained index, and prints the CUDA, TensorRT and image library versions. Keep the matched Jetson torch/torchvision installation when installing project dependencies.

## Run the selected model

Use a Jetson environment with the tested CUDA-enabled PyTorch and torchvision builds listed above. The `python` command below refers to that environment. Run from the release root, after materializing the Git LFS assets and the v11 camera files. The detector and fusion checkpoint hashes are checked by the commands. Builds and replay output live in writable directories. In a fresh release checkout, run the following commands to materialize the camera data. The deterministic input bundles can also be prepared on the workstation and copied with their manifests to the board. [Release asset instructions](REPRODUCE.md)

```bash
git lfs pull
python scripts/unpack_assets.py --groups validation_v11
```

```bash
python -c "import torch, torchvision, tensorrt; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
python jetson/prepare.py --out jetson_inputs/tune --partition tune
python jetson/prepare.py --out jetson_inputs/evaluation --partition evaluation
python jetson/export_fusion.py --out jetson_build
CUDA_VISIBLE_DEVICES=-1 python jetson/export_detector.py \
  --checkpoint assets/weights/fruit3_detector.pt --out jetson_build
python jetson/detector_engine.py --folder jetson_build
```

Build the static engine on the target board. The exporter traces the selected checkpoint under CUDA FP16 autocast, leaves the sensitive fusion arithmetic in FP32, exports explicit types at ONNX opset 17, and builds a strongly typed TensorRT graph with TF32 disabled. The build receipt binds the checkpoint, ONNX graph and engine by SHA-256. The on-device export uses ONNX 1.21.0 and the Jetson TensorRT executable at `/usr/src/tensorrt/bin/trtexec`. The engine accepts aligned 1 × 3 × 480 × 640 RGB and 1 × 1 × 480 × 640 NIR float32 tensors. Native-size prediction runs the same selected checkpoint in PyTorch mixed precision.

The detector exporter reads the single frozen three-class checkpoint, emits a fixed 1 × 3 × 640 × 640 ONNX graph, and leaves NMS in the stock Ultralytics implementation. The target builds a TensorRT FP16 engine with FP16 input/output and TF32 disabled. To reproduce the measured ONNX computation graph and initializers, run the CPU detector-export command in the release workstation environment with torch 2.11.0+cu128, Ultralytics 8.4.211 and ONNX 1.23.2. Copy `fruit3_detector.onnx` and `detector_export.json` from that output folder into `jetson_build/` on the board before running the detector-engine command. The one-board workflow above can produce a different graph digest, which the local build and quality receipts record. Re-exporting with the published script in the measured workstation environment produced identical graph and initializer bytes. Only the ONNX metadata field `date` differed. Restoring the recorded export date reproduced the measured file digest. The [detector export receipt](../results/jetson/detector_build/detector_export.json) and [source replay check](../results/jetson/detector_build/source_replay.json) record both file digests, the shared graph digest and the compiler executable digest.

```bash
python jetson/deploy.py --track nonfruit --rgb rgb.png --nir nir.png --canvas 640x480 \
  --compiled jetson_build --output fused.png
python jetson/deploy.py --track fruit --rgb rgb.png --nir nir.png --canvas 640x480 \
  --compiled jetson_build --output fused.png --detections fruit.json
```

Use `--canvas native` to produce an output at the source crop dimensions. Inputs must be aligned 8-bit RGB and one-channel NIR with matching dimensions. The fruit JSON returns every retained detection with class, score, fusion-canvas coordinates and corresponding native-input coordinates. PNG and JSON writing are outside the processing benchmark.

## Reproduce the timing and quality results

```bash
python jetson/hardware.py --out jetson_runs/hardware.json
python jetson/quality.py --bundle jetson_inputs/tune --compiled jetson_build \
  --canvas 640x480 --out jetson_runs/quality_tune
python jetson/qualify.py jetson_runs/quality_tune
python jetson/prepare.py --out jetson_inputs/tune_fruit_full --partition tune --tracks fruit --per-stratum 10000
python jetson/compare_detector.py --bundle jetson_inputs/tune_fruit_full \
  --compiled jetson_build --out jetson_runs/detector_qualification
python jetson/benchmark.py --bundle jetson_inputs/tune --compiled jetson_build \
  --out jetson_runs/proposed --methods proposed --canvas 640x480 --modes overlap \
  --repeats 5 --seconds 60 --warmup 8
python jetson/summarize.py jetson_runs/proposed
python jetson/benchmark.py --bundle jetson_inputs/tune --compiled jetson_build \
  --out jetson_runs/baselines --methods classical original_dvn --canvas 640x480 --modes overlap \
  --repeats 3 --seconds 60 --warmup 8
python jetson/summarize.py jetson_runs/baselines
python jetson/quality.py --bundle jetson_inputs/evaluation --compiled jetson_build \
  --out jetson_runs/quality_native --canvas native --compare-batch8
python jetson/quality.py --bundle jetson_inputs/evaluation --compiled jetson_build \
  --out jetson_runs/quality_640 --canvas 640x480 --compare-batch8
python jetson/verify_handoff.py --bundle jetson_inputs/evaluation --compiled jetson_build \
  --out jetson_runs/handoff.json --methods proposed
python jetson/benchmark.py --bundle jetson_inputs/tune --compiled jetson_build \
  --out jetson_runs/schedule_control --methods proposed --modes serial overlap \
  --canvas 640x480 --repeats 2 --seconds 5 --warmup 8
python jetson/summarize.py jetson_runs/schedule_control
```

For an optional comparison to the complete released workstation archive, copy the native quality receipt and its input manifest to the release checkout and run the command below. The check verifies the checkpoint, detector, source image hashes and the archive digest before comparing the same native pairs.

```bash
python jetson/compare_release.py --bundle jetson_inputs/evaluation \
  --quality jetson_runs/quality_native --out jetson_runs/native_cross_device.json
```

Each benchmark directory records the source and asset hashes, exact frame order, varied trial schedule, environment, telemetry, raw per-frame timings and completion status. An interrupted run can resume into the same directory with identical settings. To compare serial replay and CPU/GPU overlap on a new target, specify `--modes serial overlap` and use a separate output directory. For a nonfruit frame, `fusion_host_span_ms` ends after the fused image reaches CPU memory. For fruit on the direct path, it ends when fusion work has been submitted. CUDA event spans can include idle time between host submissions, especially for classical CPU fusion. Use completed-frame wall time for FPS. See the [measured results](JETSON_RESULTS.md) for latency percentiles and precision checks.


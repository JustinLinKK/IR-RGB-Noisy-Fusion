# Jetson no-light fruit class ablation

Run from the release root with the v11 camera files, released weights and the selected 640 × 480 fusion and frozen detector engines in `jetson_build/`. The measured target is a Jetson Orin Nano Super running L4T R36.5, CUDA 12.6, PyTorch 2.8.0, torchvision 0.23.0 and Ultralytics 8.4.211. The release deployment guide covers asset materialization, environment checks and on-device engine builds. [Jetson deployment guide](../../docs/JETSON_DEPLOYMENT.md) · [Recorded native environment](../../results/dark_ablation/environment_native.json)

```bash
python jetson/dark_ablation/prepare.py --out dark_inputs
python jetson/dark_ablation/native.py --bundle dark_inputs --out dark_work
python jetson/dark_ablation/timing.py --bundle dark_inputs --out dark_work
python jetson/dark_ablation/summarize.py --bundle dark_inputs --out dark_work
python jetson/dark_ablation/check_archive.py --out dark_work
python jetson/dark_ablation/verify.py --out dark_work
```

Preparation can run on the workstation. Transfer the entire `dark_inputs/` folder to the board for native inference and timing. Native inference writes one resumable file per source under `dark_work/pairs/`. The summarizer and workstation archive check use CPU. To rescore the included predictions without inference, run the following commands on a workstation with the release Python dependencies, materialized v11 data and Git LFS assets.

```bash
python jetson/dark_ablation/prepare.py --out dark_inputs
cp -r results/dark_ablation dark_rescore
python jetson/dark_ablation/summarize.py --bundle dark_inputs --out dark_rescore
python jetson/dark_ablation/check_archive.py --out dark_rescore
```

The original 112-source evaluation, retained 95-source evaluation with the full detector, and retained 95-source evaluation with orange suppressed are recorded as A, B and C. Restriction zeros orange before argmax and NMS. The two postprocessing branches share the original class IDs, box coordinates and detector forward pass. The timing loop uses a separate 640 × 480 replay of the retained cohort. [Full protocol and metric definitions](../../docs/DARK_ABLATION_REPRODUCE.md) · [Native receipt](../../results/dark_ablation/native_receipt.json) · [Timing trials](../../results/dark_ablation/timing/summary.json)

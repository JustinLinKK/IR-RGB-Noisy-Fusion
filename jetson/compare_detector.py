#!/usr/bin/env python3
"""Compare compiled and stock FP16 inference from the same frozen fruit detector."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import torch

import deployment
import replay as rp
from quality import mapped_annotation
from replay import io
from ir_fusion_denoise import metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--compiled", type=Path, default=rp.ROOT / "jetson_build")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    io.setup()
    ck = rp.ROOT / "assets/weights/proposed.pt"
    assets = deployment.assets(args.compiled, ck)
    rt = deployment.runtime("proposed", "fruit", ck, "640x480", args.compiled)
    engine = rt.fast.inference
    eager = rt.fast.predictor.inference
    rows = {}
    groups = defaultdict(list)
    targets = {}
    for item in rp.frames(args.bundle, "fruit", "640x480"):
        key = item["key"]
        rgb, nir, _, _ = rp.decode(item)
        fused = rt.fuse(rgb, nir)
        rt.fast.inference = eager
        reference, _ = rt.detect(fused)
        rt.fast.inference = engine
        candidate, _ = rt.detect(fused)
        rows[key] = {"eager": reference, "trt": candidate}
        groups["all"].append(key)
        groups["noise/" + key.split("/")[-1]].append(key)
        groups["light/" + item["sample"]["condition"]].append(key)
        targets[key] = mapped_annotation(item)
    summary = {}
    for group, keys in groups.items():
        subset = {k: targets[k] for k in keys}
        summary[group] = {
            name: metrics.detection(subset, {k: rows[k][name] for k in keys})
            for name in ("eager", "trt")
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "predictions.json.gz").write_bytes(
        gzip.compress(
            json.dumps(rows, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
    delta = 100 * (summary["all"]["eager"]["map50"] - summary["all"]["trt"]["map50"])
    receipt = {
        "weights": rp.verify_weights(ck),
        "backend": assets,
        "detector_engine": io.read(args.compiled / "detector_engine.json"),
        "manifest_sha256": io.sha(args.bundle / "manifest.json"),
        "summary": summary,
        "exact_prediction_sets": sum(
            row["eager"] == row["trt"] for row in rows.values()
        ),
        "frames": len(rows),
        "map50_loss_points": delta,
        "within_proposal_map50_tolerance": delta <= 0.5,
    }
    io.write(args.out / "summary.json", receipt)
    print("Frames", len(rows), "mAP50 loss (points)", delta, flush=True)
    if delta > 0.5:
        raise SystemExit(3)


if __name__ == "__main__":
    main()

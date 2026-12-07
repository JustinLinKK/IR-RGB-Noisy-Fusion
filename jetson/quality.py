#!/usr/bin/env python3
"""Compare native and standardized deployment outputs with fixed fruit labels."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
import statistics

import numpy as np
import torch
import deployment
import replay as rp
from replay import io
from ir_fusion_denoise import metrics


def mapped_annotation(item):
    ann = deepcopy(item["sample"]["annotation"])
    g = item["geometry"]
    h, w = item["native_hw"]
    for field in ("annotations", "ignore_regions"):
        for box in ann.get(field, []):
            x1, y1, x2, y2 = box["bbox"]
            box["bbox"] = [
                x1 * g.fit_width / w + g.left,
                y1 * g.fit_height / h + g.top,
                x2 * g.fit_width / w + g.left,
                y2 * g.fit_height / h + g.top,
            ]
    return ann


def difference(a, b):
    d = np.abs(a - b)
    return {
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "exact": bool(np.array_equal(a, b)),
    }


def deployed_boxes(runtime, compiled_detector, fused_image):
    if compiled_detector is None:
        return runtime.detect(fused_image)[0]
    return compiled_detector(io.tensor(fused_image))[0]


def collect(args, factory=None):
    io.setup()
    weights = rp.verify_weights(args.checkpoint)
    results = {}
    aggregate = {}
    compare_modes = ["deployed", "release_amp", "fp32_fusion"]
    for track in args.tracks:
        seq = rp.frames(args.bundle, track, args.canvas)
        rt = rp.Runtime(
            "proposed", track, args.checkpoint, factory() if factory else None
        )
        compiled_detector = None
        if track == "fruit" and args.canvas == "640x480":
            from detector_engine import DetectorEngine
            from handoff import DeviceDetector

            compiled_detector = DeviceDetector(rt)
            compiled_detector.inference = DetectorEngine(
                args.compiled, rp.ROOT / "assets/weights/fruit3_detector.pt"
            )

        # When eager is the deployment backend the same module computes both references.
        ref_net = rt.net if rt.net is not None else rp.model.load(args.checkpoint)[0]
        results[track] = {}
        targets = {}
        for item in seq:
            key = item["key"]
            r, n, _, _ = rp.decode(item)
            tr, tn = io.tensor(r), io.tensor(n)
            with torch.inference_mode():
                fused = rt.fuse(r, n)
                if factory:
                    with torch.autocast("cuda", dtype=torch.float16):
                        amp = io.numpy(ref_net(tr, tn))
                else:
                    amp = fused
                gold = io.numpy(ref_net(tr, tn))
            out = {
                "pixel_sha256": metrics.phash(fused),
                "input_sha256": {"rgb": metrics.phash(r), "nir": metrics.phash(n)},
                "vs_release_amp": difference(fused, amp),
                "vs_fp32_fusion": difference(fused, gold),
                "native_hw": item["native_hw"],
                "output_hw": fused.shape[:2],
                "condition": item["sample"]["condition"],
                "noise": key.split("/")[-1],
            }
            vals = {"deployed": fused, "release_amp": amp, "fp32_fusion": gold}
            if track == "fruit":
                targets[key] = mapped_annotation(item)
                pred = {
                    k: rt.detect(v)[0]
                    for k, v in vals.items()
                    if k != "release_amp" or factory
                }
                if not factory:
                    pred["release_amp"] = pred["deployed"]
                if compiled_detector is not None:
                    pred["deployed_fusion_stock_detector"] = pred["deployed"]
                    pred["deployed"] = deployed_boxes(rt, compiled_detector, fused)
                if args.compare_batch8:
                    # Same fused input repeated eight times isolates detector batch effects.
                    # Ultralytics receives eight actual images with fixed square letterbox.
                    pred["release_amp_batch8"] = metrics.predict_batch(
                        rt.detector, [amp] * 8
                    )[0]
                out["predictions"] = pred
            else:
                paths = item["sample"]["files"]
                g = item["geometry"]
                target = (
                    rp.fit(
                        io.image(args.bundle / paths["postech_reference"]), g
                    ).astype(np.float32)
                    / 255
                )
                mask = (
                    rp.fit(
                        io.image(args.bundle / paths["valid_mask"], True), g, mask=True
                    )
                    > 0
                )
                out["quality"] = {
                    k: metrics.masked_quality(v, target, mask) for k, v in vals.items()
                }
            results[track][key] = out
        # One full bounded-lookahead pass overlaps decoding frame k+1 with inference on k.
        with ThreadPoolExecutor(max_workers=1) as worker:
            future = worker.submit(rp.decode, seq[0])
            for idx, item in enumerate(seq):
                r, n, _, _ = future.result()
                if idx + 1 < len(seq):
                    future = worker.submit(rp.decode, seq[idx + 1])
                fused = rt.fuse(r, n)
                expected = results[track][item["key"]]
                expected["overlap_pixels_exact"] = (
                    metrics.phash(fused) == expected["pixel_sha256"]
                )
                if track == "fruit":
                    expected["overlap_predictions_exact"] = (
                        deployed_boxes(rt, compiled_detector, fused)
                        == expected["predictions"]["deployed"]
                    )
                if not expected["overlap_pixels_exact"] or not expected.get(
                    "overlap_predictions_exact", True
                ):
                    raise ValueError(
                        "Overlap changed the deployed output for " + item["key"]
                    )
        cells = defaultdict(list)
        for key, d in results[track].items():
            cells["all"].append(key)
            cells["noise/" + d["noise"]].append(key)
            cells["light/" + d["condition"]].append(key)
        agg = {}
        for group, keys in cells.items():
            if track == "fruit":
                modes = list(results[track][keys[0]]["predictions"])
                agg[group] = {
                    m: metrics.detection(
                        {k: targets[k] for k in keys},
                        {k: results[track][k]["predictions"][m] for k in keys},
                    )
                    for m in modes
                }
            else:
                agg[group] = {
                    m: {
                        metric: statistics.mean(
                            results[track][k]["quality"][m][metric]
                            for k in keys
                            if results[track][k]["quality"][m][metric] is not None
                        )
                        for metric in ("psnr", "ssim", "mse", "edge_error")
                    }
                    for m in compare_modes
                }
                agg[group]["frames"] = len(keys)
        aggregate[track] = agg
        print("Completed", track, len(seq), flush=True)
        del ref_net, rt
        torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frames.json.gz").write_bytes(
        gzip.compress(
            json.dumps(results, allow_nan=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )
    io.write(
        args.out / "summary.json",
        {
            "complete": True,
            "weights": weights,
            "backend": getattr(args, "backend", "eager"),
            "canvas": args.canvas,
            "compare_batch8": args.compare_batch8,
            "manifest_sha256": io.sha(args.bundle / "manifest.json"),
            "partition": io.read(args.bundle / "manifest.json")["partition"],
            "aggregate": aggregate,
            "overlap_matches_all_fused_pixels_and_detections": True,
        },
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiled", type=Path, default=rp.ROOT / "jetson_build")
    p.add_argument("--bundle", required=True, type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=rp.ROOT / "assets/weights/proposed.pt"
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--canvas", choices=["native", "640x480"], default="native")
    p.add_argument(
        "--tracks",
        nargs="+",
        choices=["fruit", "nonfruit"],
        default=["fruit", "nonfruit"],
    )
    p.add_argument("--compare-batch8", action="store_true")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    args.backend = deployment.assets(args.compiled, args.checkpoint, args.canvas)
    collect(
        args, deployment.fusion_backend(args.compiled, args.checkpoint, args.canvas)
    )

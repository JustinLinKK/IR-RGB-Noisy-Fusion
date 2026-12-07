#!/usr/bin/env python3
"""Compare every detector input, box, label and score on the direct GPU path."""

import argparse
import numpy as np
from pathlib import Path
import torch
import replay as rp
from replay import io
from ir_fusion_denoise import metrics
from quality import mapped_annotation
import deployment


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, default=rp.ROOT / "assets/weights/proposed.pt"
    )
    p.add_argument("--compiled", type=Path, default=rp.ROOT / "jetson_build")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["proposed"],
        choices=["proposed", "original_dvn", "classical"],
    )
    a = p.parse_args()
    io.setup()
    items = rp.frames(a.bundle, "fruit", "640x480")
    chosen = deployment.assets(a.compiled, a.checkpoint)
    allrows = {}
    for method in a.methods:
        rt = deployment.runtime(method, "fruit", a.checkpoint, "640x480", a.compiled)
        rows = []
        a_pred = {}
        b_pred = {}
        for item in items:
            r, n, _, _ = rp.decode(item)
            fused = rt.fuse(r, n)
            host = io.numpy(fused)
            cpu_u8 = np.rint(np.clip(host, 0, 1) * 255).astype(np.uint8)
            cpu_im = rt.fast.predictor.preprocess(
                [np.ascontiguousarray(cpu_u8[:, :, ::-1])]
            )
            direct_im = rt.fast.prepare(fused)
            same_input = torch.equal(cpu_im, direct_im)
            rt.fast.events[0].record()
            expected, _ = rt.fast.from_prepared(cpu_im)
            actual, _ = rt.detect(fused)
            rows.append(
                {
                    "key": item["key"],
                    "detector_input_exact": same_input,
                    "predictions_exact": actual == expected,
                    "reference_boxes": len(expected),
                    "direct_boxes": len(actual),
                }
            )
            a_pred[item["key"]] = actual
            b_pred[item["key"]] = expected
        gt = {item["key"]: mapped_annotation(item) for item in items}
        allrows[method] = {
            "checks": rows,
            "direct_score": metrics.detection(gt, a_pred),
            "reference_score": metrics.detection(gt, b_pred),
        }
    result = {
        "weights": rp.verify_weights(a.checkpoint),
        "bundle_sha256": io.sha(a.bundle / "manifest.json"),
        "backend": chosen,
        "methods": allrows,
        "all_exact": all(
            x["detector_input_exact"] and x["predictions_exact"]
            for v in allrows.values()
            for x in v["checks"]
        ),
    }
    io.write(a.out, result)
    print("Exact handoff:", result["all_exact"], flush=True)
    if not result["all_exact"]:
        raise ValueError("GPU handoff parity failed")


if __name__ == "__main__":
    main()

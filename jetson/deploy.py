#!/usr/bin/env python3
"""Fuse one aligned RGB/NIR pair and optionally run the frozen three-class detector."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import deployment
import replay as rp
from replay import io


def read_sensors(rgb_path, nir_path):
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_UNCHANGED)
    nir = cv2.imread(str(nir_path), cv2.IMREAD_UNCHANGED)
    if rgb is None or nir is None:
        raise ValueError("Could not decode both sensor inputs")
    if rgb.dtype != np.uint8 or nir.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB and an 8-bit grayscale NIR pair")
    if (
        rgb.ndim != 3
        or rgb.shape[-1] != 3
        or nir.ndim != 2
        or rgb.shape[:2] != nir.shape
    ):
        raise ValueError(
            "Expected aligned three-channel RGB and one-channel NIR at identical dimensions"
        )
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), nir


def native_boxes(dets, shape, geom):
    h, w = shape

    def inverse(x, index):
        offset, scale, size = (
            (geom.left, geom.fit_width / w, w)
            if index % 2 == 0
            else (geom.top, geom.fit_height / h, h)
        )
        return float(np.clip((x - offset) / scale, 0, size))

    return [
        dict(
            class_id=p["class_id"],
            label=io.CLASSES[p["class_id"]],
            score=p["score"],
            bbox_canvas_xyxy=p["bbox"],
            bbox_native_xyxy=[inverse(x, j) for j, x in enumerate(p["bbox"])],
        )
        for p in dets
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiled", type=Path, default=rp.ROOT / "jetson_build")
    p.add_argument("--rgb", type=Path, required=True)
    p.add_argument("--nir", type=Path, required=True)
    p.add_argument("--track", choices=["fruit", "nonfruit"], required=True)
    p.add_argument("--canvas", choices=["native", "640x480"], default="native")
    p.add_argument(
        "--output", type=Path, required=True, help="Destination fused RGB PNG"
    )
    p.add_argument(
        "--detections",
        type=Path,
        help="Required for fruit mode; destination JSON with all NMS results",
    )
    a = p.parse_args()
    if a.track == "fruit" and a.detections is None:
        p.error("Fruit mode requires --detections")
    io.setup()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation is required")
    assets = {
        Path(v["path"]).name: v["sha256"]
        for v in io.read(rp.ROOT / "assets/manifest.json")["weights"]
    }
    ck = rp.ROOT / "assets/weights/proposed.pt"
    weight_hash = io.sha(ck)
    if weight_hash != assets[ck.name]:
        raise ValueError("Fusion checkpoint does not match release manifest")
    if (
        a.track == "fruit"
        and io.sha(rp.ROOT / "assets/weights/fruit3_detector.pt")
        != assets["fruit3_detector.pt"]
    ):
        raise ValueError("Detector does not match release manifest")
    rgb, nir = read_sensors(a.rgb, a.nir)
    geom = rp.geometry(nir.shape, a.canvas)
    r = rp.fit(rgb, geom).astype(np.float32) / 255
    n = rp.fit(nir, geom).astype(np.float32) / 255
    deployment.assets(a.compiled, ck, a.canvas)
    runtime = deployment.runtime("proposed", a.track, ck, a.canvas, a.compiled)
    fused = runtime.fuse(r, n)
    io.png(a.output, io.numpy(fused) if isinstance(fused, torch.Tensor) else fused)
    if a.track == "fruit":
        preds, _ = runtime.detect(fused)
        io.write(
            a.detections,
            {
                "checkpoint_sha256": weight_hash,
                "detector_sha256": assets["fruit3_detector.pt"],
                "classes": io.CLASSES,
                "native_hw": nir.shape,
                "canvas": a.canvas,
                "geometry": vars(geom),
                "detections": native_boxes(preds, nir.shape, geom),
            },
        )


if __name__ == "__main__":
    main()

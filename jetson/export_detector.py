#!/usr/bin/env python3
"""Export the fixed three-class detector on CPU, retaining checkpoint provenance."""

import argparse
import json
from pathlib import Path
import shutil
from ultralytics import YOLO
import torch
import hashlib


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    copied = a.out / "fruit3_detector.pt"
    shutil.copy2(a.checkpoint, copied)
    net = YOLO(str(copied))
    names = net.names
    if names != {0: "apple", 1: "orange", 2: "banana"}:
        raise ValueError("Unexpected classes")
    path = Path(
        net.export(
            format="onnx",
            batch=1,
            imgsz=640,
            device="cpu",
            opset=17,
            simplify=False,
            dynamic=False,
            nms=False,
        )
    )
    info = {
        "checkpoint_sha256": sha(a.checkpoint),
        "onnx_sha256": sha(path),
        "classes": names,
        "fixed_input": [1, 3, 640, 640],
        "export_precision": "FP32",
        "baked_nms": False,
    }
    (a.out / "detector_export.json").write_text(json.dumps(info, indent=2) + "\n")

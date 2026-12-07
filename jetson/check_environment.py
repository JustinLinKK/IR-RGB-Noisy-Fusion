#!/usr/bin/env python3
"""Verify the CUDA detector, TensorRT and image libraries on a Jetson."""

from pathlib import Path

import cv2
import numpy as np
import onnx
import PIL
import tensorrt as trt
import torch
import torchvision
import ultralytics


def main():
    if not Path("/etc/nv_tegra_release").exists() or not torch.cuda.is_available():
        raise RuntimeError("A Jetson CUDA-enabled PyTorch runtime is required")
    if not Path("/usr/src/tensorrt/bin/trtexec").is_file():
        raise FileNotFoundError("Install the matching JetPack TensorRT tools")
    boxes = torch.tensor(
        [[0, 0, 10, 10], [1, 1, 9, 9]], device="cuda", dtype=torch.float32
    )
    scores = torch.tensor([0.9, 0.8], device="cuda")
    selected = torchvision.ops.nms(boxes, scores, 0.5)
    if selected.device.type != "cuda" or selected.cpu().tolist() != [0]:
        raise RuntimeError("CUDA torchvision NMS sanity check failed")
    print("CUDA NMS passed on", torch.cuda.get_device_name())
    print(
        "PyTorch",
        torch.__version__,
        "torchvision",
        torchvision.__version__,
        "CUDA",
        torch.version.cuda,
        "cuDNN",
        torch.backends.cudnn.version(),
        "TensorRT",
        trt.__version__,
    )
    print(
        "OpenCV",
        cv2.__version__,
        "NumPy",
        np.__version__,
        "Pillow",
        PIL.__version__,
        "Ultralytics",
        ultralytics.__version__,
        "ONNX",
        onnx.__version__,
    )


if __name__ == "__main__":
    main()

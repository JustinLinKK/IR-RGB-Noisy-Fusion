#!/usr/bin/env python3
"""Build and call the fixed detector's FP16 TensorRT graph with external stock NMS."""

import argparse
from pathlib import Path
import subprocess
import torch
import tensorrt as trt
from replay import io


def build(folder):
    meta = io.read(folder / "detector_export.json")
    source = folder / "fruit3_detector.onnx"
    if io.sha(source) != meta["onnx_sha256"]:
        raise ValueError("Detector ONNX hash mismatch")
    engine = folder / "fruit3_detector.engine"
    argv = [
        "/usr/src/tensorrt/bin/trtexec",
        "--onnx=" + str(source),
        "--saveEngine=" + str(engine),
        "--fp16",
        "--noTF32",
        "--inputIOFormats=fp16:chw",
        "--outputIOFormats=fp16:chw",
        "--memPoolSize=workspace:1024",
        "--builderOptimizationLevel=3",
        "--skipInference",
    ]
    with (folder / "detector_build.log").open("w") as log:
        subprocess.run(argv, check=True, stdout=log, stderr=subprocess.STDOUT)
    io.write(
        folder / "detector_engine.json",
        {
            "build": argv,
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "engine_sha256": io.sha(engine),
            "onnx_sha256": io.sha(source),
        },
    )


class DetectorEngine:
    def __init__(self, folder, checkpoint):
        meta = io.read(folder / "detector_engine.json")
        path = folder / "fruit3_detector.engine"
        if (
            io.sha(checkpoint) != meta["checkpoint_sha256"]
            or io.sha(path) != meta["engine_sha256"]
        ):
            raise ValueError("Detector engine provenance failed")
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        self.context = self.engine.create_execution_context()
        if self.engine.num_io_tensors != 2:
            raise ValueError("Unexpected detector network IO")
        self.input = self.engine.get_tensor_name(0)
        self.result = self.engine.get_tensor_name(1)
        if (
            self.engine.get_tensor_mode(self.input) != trt.TensorIOMode.INPUT
            or self.engine.get_tensor_dtype(self.input) != trt.float16
        ):
            raise ValueError("Expected FP16 detector input")
        if self.engine.get_tensor_dtype(self.result) != trt.float16 or tuple(
            self.engine.get_tensor_shape(self.result)
        ) != (1, 7, 8400):
            raise ValueError("Unexpected detector output")
        self.out = torch.empty((1, 7, 8400), dtype=torch.float16, device="cuda")
        self.context.set_tensor_address(self.result, self.out.data_ptr())

    def __call__(self, image):
        if (
            tuple(image.shape) != (1, 3, 640, 640)
            or image.dtype != torch.float16
            or not image.is_contiguous()
        ):
            raise ValueError("Expected contiguous FP16 RGB square")
        self.context.set_tensor_address(self.input, image.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("Detector TensorRT inference failed")
        return self.out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, required=True)
    build(p.parse_args().folder)

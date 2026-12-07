#!/usr/bin/env python3
"""Build the selected fixed-size fusion graph on the target Jetson."""

import argparse
import gc
from pathlib import Path
import subprocess
import torch
import replay as rp
from replay import io


def export(args):
    io.setup()
    args.out.mkdir(parents=True, exist_ok=True)
    source, _ = rp.model.load(args.checkpoint)
    r = torch.rand(1, 3, 480, 640, device="cuda")
    n = torch.rand(1, 1, 480, 640, device="cuda")
    # Freeze actual CUDA autocast choices into explicit half/float operators.
    # PyTorch's JIT autocast rewrite is redundant with the captured operator types.
    torch._C._jit_set_autocast_mode(False)
    with (
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.float16, cache_enabled=False),
    ):
        traced = torch.jit.trace(source, (r, n), check_trace=False)
        traced = torch.jit.freeze(traced)
    onnx_file = args.out / "fusion.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            traced,
            (r, n),
            str(onnx_file),
            input_names=["rgb", "nir"],
            output_names=["fused"],
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )
    del traced, source, r, n
    gc.collect()
    torch.cuda.empty_cache()
    build = [
        "/usr/src/tensorrt/bin/trtexec",
        "--onnx=" + str(onnx_file),
        "--saveEngine=" + str(args.out / "fusion.engine"),
        "--stronglyTyped",
        "--noTF32",
        "--memPoolSize=workspace:1024",
        "--builderOptimizationLevel=3",
        "--skipInference",
    ]
    io.write(
        args.out / "export.json",
        {
            "checkpoint_sha256": io.sha(args.checkpoint),
            "onnx_sha256": io.sha(onnx_file),
            "build": build,
            "inputs": [[1, 3, 480, 640], [1, 1, 480, 640]],
        },
    )
    with (args.out / "build.log").open("w") as log:
        subprocess.run(build, stdout=log, stderr=subprocess.STDOUT, check=True)
    receipt = io.read(args.out / "export.json")
    receipt["engine_sha256"] = io.sha(args.out / "fusion.engine")
    io.write(args.out / "export.json", receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--checkpoint", type=Path, default=rp.ROOT / "assets/weights/proposed.pt"
    )
    export(p.parse_args())

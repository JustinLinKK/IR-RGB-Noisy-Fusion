#!/usr/bin/env python3
"""Measure completed, batch-one paired frames on an NVIDIA Jetson."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import gzip
import json
from pathlib import Path
import platform
import random
import subprocess
import time

import cv2
import numpy as np
import torch

import deployment
import replay as rp
from replay import io


def command(*argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=8)
        return {"status": p.returncode, "output": (p.stdout + p.stderr).strip()}
    except (OSError, subprocess.TimeoutExpired) as err:
        return {"error": str(err)}


def env():
    from importlib.metadata import version

    return {
        "utc": datetime.now(timezone.utc).isoformat(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "device": torch.cuda.get_device_name(),
        "board": Path("/proc/device-tree/model").read_bytes().rstrip(b"\x00").decode(),
        "l4t": Path("/etc/nv_tegra_release").read_text().splitlines()[0],
        "libraries": {
            k: version(k)
            for k in ("torch", "torchvision", "ultralytics", "Pillow", "numpy")
        },
        "opencv": cv2.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nvpmodel": command("nvpmodel", "-q"),
        "clocks": command("jetson_clocks", "--show"),
        "memory": command("free", "-m"),
    }


def warm(rt, items, count):
    for i in range(count):
        r, n, _, _ = rp.decode(items[i % len(items)])
        fused = rt.fuse(r, n)
        if isinstance(fused, torch.Tensor):
            if fused.shape != (1, 3, *n.shape) or not bool(torch.isfinite(fused).all()):
                raise ValueError("Invalid device fusion output")
        elif (
            fused.shape != r.shape
            or not np.isfinite(fused).all()
            or fused.min() < 0
            or fused.max() > 1
        ):
            raise ValueError("Invalid fused RGB output")
        if rt.detector is not None:
            rt.detect(fused)
    torch.cuda.synchronize()


def trial(rt, sequence, mode, seconds):
    rows = []
    wall = time.perf_counter
    cpu = time.process_time()
    torch.cuda.synchronize()
    start = wall()
    end = start
    with (
        ThreadPoolExecutor(max_workers=1) if mode == "overlap" else nullcontext()
    ) as pool:
        while not rows or end - start < seconds:
            if pool is not None:
                submitted = wall()
                future = pool.submit(rp.decode, sequence[0])
            for i, item in enumerate(sequence):
                if pool is None:
                    submitted = wall()
                    r, n, t0, t1 = rp.decode(item)
                else:
                    r, n, t0, t1 = future.result()
                admitted = submitted
                if pool is not None and i + 1 < len(sequence):
                    submitted = wall()
                    future = pool.submit(rp.decode, sequence[i + 1])
                service = wall()
                fused = rt.fuse(r, n)
                after_fusion = wall()
                det_stages = {}
                if rt.detector is not None:
                    _, det_stages = rt.detect(fused)
                torch.cuda.synchronize()
                end = wall()
                rows.append(
                    {
                        "key": item["key"],
                        "latency_ms": (end - admitted) * 1000,
                        "decode_normalize_ms": (t1 - t0) * 1000,
                        "ready_wait_ms": (service - t1) * 1000,
                        "fusion_host_span_ms": (after_fusion - service) * 1000,
                        "detector_and_sync_ms": (end - after_fusion) * 1000,
                        "yolo_stage_ms": det_stages,
                    }
                )
    end = wall()
    return {
        "frames": len(rows),
        "elapsed_s": end - start,
        "fps": len(rows) / (end - start),
        "cpu_core_equivalents": (time.process_time() - cpu) / (end - start),
        "rows": rows,
    }


def write_raw(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(
        gzip.compress(
            json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), mtime=0
        )
    )
    tmp.replace(path)


def run(args):
    io.setup()
    if (
        platform.machine() != "aarch64"
        or not Path("/etc/nv_tegra_release").exists()
        or not torch.cuda.is_available()
    ):
        raise RuntimeError("This benchmark requires an NVIDIA Jetson with CUDA")
    if args.repeats < 1 or args.seconds < 0 or args.warmup < 1:
        raise ValueError("Invalid replay settings")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    weights = rp.verify_weights(args.checkpoint)
    items = {t: rp.frames(args.bundle, t, args.canvas) for t in args.tracks}
    # Every trial finishes whole cycles, so methods see identical sample proportions.
    for t, seq in items.items():
        random.Random("jetson-v1:" + t).shuffle(seq)
    spec = {
        "weights": weights,
        "manifest_sha256": io.sha(args.bundle / "manifest.json"),
        "partition": io.read(args.bundle / "manifest.json")["partition"],
        "native_shapes": {
            t: sorted({tuple(q["native_hw"]) for q in seq}) for t, seq in items.items()
        },
        "frame_keys": {t: [q["key"] for q in seq] for t, seq in items.items()},
        "canvas": args.canvas,
        "methods": args.methods,
        "tracks": args.tracks,
        "modes": args.modes,
        "seconds": args.seconds,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "batch": 1,
        "backend": deployment.assets(args.compiled, args.checkpoint, args.canvas),
        "code_sha256": {
            f: io.sha(Path(__file__).with_name(f))
            for f in tuple(sorted(q.name for q in Path(__file__).parent.glob("*.py")))
        },
    }
    spec["executed_methods"] = args.methods
    spec["release_source_sha256"] = {
        name: io.sha(rp.ROOT / "ir_fusion_denoise" / name)
        for name in (
            "model.py",
            "backbone.py",
            "io.py",
            "baselines.py",
            "metrics.py",
            "noise.py",
        )
    }
    # Round-trip normalizes tuples before checking compatibility with a prior run.
    spec = json.loads(json.dumps(spec))
    if (out / "protocol.json").exists() and io.read(out / "protocol.json") != spec:
        raise RuntimeError("Output directory belongs to a different protocol")
    io.write(out / "protocol.json", spec)
    if not (out / "environment_start.json").exists():
        io.write(out / "environment_start.json", env())
    schedule = []
    for rep in range(args.repeats):
        cells = [
            (rep, m, t, mode)
            for m in args.methods
            for t in args.tracks
            for mode in args.modes
        ]
        random.Random(253000 + rep).shuffle(cells)
        schedule.extend(cells)
    io.write(out / "schedule.json", schedule)
    stamp = time.time_ns()
    with (out / f"tegrastats_{stamp}.log").open("w") as log:
        tele = subprocess.Popen(
            ["tegrastats", "--interval", "1000"], stdout=log, stderr=subprocess.STDOUT
        )
        try:
            for rep, m, t, mode in schedule:
                path = out / "trials" / f"{rep:02d}_{m}_{t}_{mode}.json.gz"
                if path.exists():
                    continue
                rt = deployment.runtime(
                    m, t, args.checkpoint, args.canvas, args.compiled
                )
                warm(rt, items[t], args.warmup)
                data = trial(rt, items[t], mode, args.seconds)
                data.update(
                    repeat=rep,
                    method=m,
                    track=t,
                    mode=mode,
                    utc=datetime.now(timezone.utc).isoformat(),
                )
                write_raw(path, data)
                print(
                    f"repeat={rep} method={m} track={t} mode={mode} frames={data['frames']} FPS={data['fps']:.3f}",
                    flush=True,
                )
                del rt
                gc.collect()
                torch.cuda.empty_cache()
        finally:
            tele.terminate()
            tele.wait(timeout=10)
    io.write(out / "environment_end.json", env())
    io.write(out / "complete.json", {"trials": len(schedule), "complete": True})


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--compiled", type=Path, default=rp.ROOT / "jetson_build")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--checkpoint", type=Path, default=rp.ROOT / "assets/weights/proposed.pt"
    )
    p.add_argument("--canvas", choices=["640x480", "native"], default="640x480")
    p.add_argument(
        "--methods",
        nargs="+",
        choices=["proposed", "classical", "original_dvn"],
        default=["proposed", "classical", "original_dvn"],
    )
    p.add_argument(
        "--tracks",
        nargs="+",
        choices=["fruit", "nonfruit"],
        default=["fruit", "nonfruit"],
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["serial", "overlap"],
        default=["serial", "overlap"],
    )
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--warmup", type=int, default=8)
    return p


if __name__ == "__main__":
    run(parser().parse_args())

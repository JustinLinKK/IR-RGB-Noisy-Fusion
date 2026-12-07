"""Batch-one paired still-frame replay using the released fusion and detector."""

from dataclasses import dataclass
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ir_fusion_denoise import baselines, io, model, noise


@dataclass
class Geometry:
    height: int
    width: int
    fit_height: int
    fit_width: int
    top: int
    left: int


def geometry(shape, canvas):
    h, w = shape[:2]
    if canvas == "native":
        return Geometry(h, w, h, w, 0, 0)
    W, H = (int(x) for x in canvas.split("x"))
    scale = min(H / h, W / w)
    fh, fw = max(1, round(h * scale)), max(1, round(w * scale))
    return Geometry(H, W, fh, fw, (H - fh) // 2, (W - fw) // 2)


def fit(arr, g, *, mask=False):
    if (g.height, g.width) == arr.shape[:2] and (
        g.fit_height,
        g.fit_width,
    ) == arr.shape[:2]:
        return np.ascontiguousarray(arr)
    inner = cv2.resize(
        arr,
        (g.fit_width, g.fit_height),
        interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR,
    )
    out = np.zeros((g.height, g.width, *arr.shape[2:]), dtype=arr.dtype)
    out[g.top : g.top + g.fit_height, g.left : g.left + g.fit_width] = inner
    return out


def png(arr):
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr
    ok, enc = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError("Failed to encode replay frame")
    return enc


def frames(bundle, track, canvas):
    manifest = io.read(bundle / "manifest.json")
    if io.sha(bundle / "noise_profile.json") != manifest["noise_profile_sha256"]:
        raise ValueError("Noise profile hash differs from manifest")
    profile = io.read(bundle / "noise_profile.json")
    items = []
    for s in manifest["samples"]:
        if s["content"] != track:
            continue
        for key, path in s["files"].items():
            if io.sha(bundle / path) != s["hashes"][key]:
                raise ValueError(f"Corrupt {s['id']} {key}")
        r = io.image(bundle / s["files"]["rgb"])
        n = io.image(bundle / s["files"]["nir"], True)
        if r.shape[:2] != n.shape:
            raise ValueError("Unaligned RGB/NIR dimensions")
        g = geometry(n.shape, canvas)

        def corrupted(arr, name):
            rng = np.random.default_rng(
                io.seed("own-v9-postech-v2-fixed", s["id"], name)
            )
            q = noise.corrupt(arr.astype(np.float32) / 255, rng, profile, "medium")
            return np.rint(q * 255).astype(np.uint8)

        def variants(clean, name):
            return [png(fit(a, g)) for a in (clean, corrupted(clean, name))]

        rgb, nir = variants(r, "rgb"), variants(n, "ir")
        for i, case in enumerate(io.CASES):
            items.append(
                {
                    "key": s["id"] + "/" + case,
                    "sample": s,
                    "native_hw": n.shape,
                    "geometry": g,
                    "rgb": rgb[i & 1],
                    "nir": nir[(i >> 1) & 1],
                }
            )
    if not items:
        raise ValueError("No input frames for " + track)
    return items


def decode(item):
    start = time.perf_counter()
    rgb = cv2.cvtColor(cv2.imdecode(item["rgb"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    nir = cv2.imdecode(item["nir"], cv2.IMREAD_GRAYSCALE)
    return (
        rgb.astype(np.float32) / 255,
        nir.astype(np.float32) / 255,
        start,
        time.perf_counter(),
    )


class Runtime:
    def __init__(self, method, track, checkpoint=None, backend=None):
        self.method = method
        self.detector = None
        self.backend = backend
        self.net = None
        if method == "proposed" and backend is None:
            self.net, _ = model.load(checkpoint)
        elif method == "original_dvn":
            self.net = baselines.OriginalDVN(
                ROOT / "assets/weights/dvn_original.pth",
                ROOT / "assets/vendor/dvn/model",
            )
        if track == "fruit":
            import logging
            from ultralytics import YOLO
            from ultralytics.utils import LOGGER

            LOGGER.setLevel(logging.ERROR)
            self.detector = YOLO(str(ROOT / "assets/weights/fruit3_detector.pt"))
            if self.detector.names != dict(enumerate(io.CLASSES)):
                raise ValueError("Unexpected detector label map")

    @torch.inference_mode()
    def fuse(self, r, n):
        if self.method == "classical":
            return baselines.classical(
                r, n, {"strength": 2.0, "alpha": 0.5, "beta": 0.5}
            )
        if self.method == "original_dvn":
            return io.numpy(self.net(r, n))
        tr, tn = io.tensor(r), io.tensor(n)
        if self.backend is not None:
            return io.numpy(self.backend(tr, tn))
        with torch.autocast("cuda", dtype=torch.float16):
            return io.numpy(self.net(tr, tn))

    @torch.inference_mode()
    def detect(self, fused):
        image = Image.fromarray(np.rint(np.clip(fused, 0, 1) * 255).astype(np.uint8))
        result = self.detector.predict(
            source=[image],
            device=0,
            imgsz=640,
            conf=0.001,
            iou=0.7,
            half=True,
            rect=False,
            verbose=False,
            batch=1,
        )[0]
        data = result.boxes.data.detach().cpu().tolist()
        pred = [{"class_id": int(v[-1]), "score": v[-2], "bbox": v[:4]} for v in data]
        return pred, dict(result.speed)


def verify_weights(weight_path):
    manifest = io.read(ROOT / "assets/manifest.json")
    digests = {Path(x["path"]).name: x["sha256"] for x in manifest["weights"]}
    for name in ["dvn_original.pth", "fruit3_detector.pt"]:
        if io.sha(ROOT / "assets/weights" / name) != digests[name]:
            raise ValueError("Unexpected asset SHA-256: " + name)
    return {
        "proposed": io.sha(weight_path),
        "original_dvn": digests["dvn_original.pth"],
        "detector": digests["fruit3_detector.pt"],
    }

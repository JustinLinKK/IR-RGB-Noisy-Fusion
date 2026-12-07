import replay as rp
from replay import io

FUSION = "trt"
DEVICE_HANDOFF = True
COMPILED_DETECTOR = True


def assets(folder, checkpoint, canvas="640x480"):
    info = {
        "fusion_source_sha256": io.sha(checkpoint),
        "backend": "release mixed-precision PyTorch",
        "gpu_handoff": False,
    }
    if canvas == "native":
        return info
    info.update(backend=FUSION, gpu_handoff=DEVICE_HANDOFF)
    meta = io.read(folder / "export.json")
    if (
        meta["checkpoint_sha256"] != info["fusion_source_sha256"]
        or io.sha(folder / "fusion.engine") != meta["engine_sha256"]
    ):
        raise ValueError(
            "Fusion artifact hash or source checkpoint differs from build receipt"
        )
    info["fusion_artifact_sha256"] = meta["engine_sha256"]
    detector_meta = io.read(folder / "detector_engine.json")
    if detector_meta["checkpoint_sha256"] != io.sha(
        rp.ROOT / "assets/weights/fruit3_detector.pt"
    ) or detector_meta["engine_sha256"] != io.sha(folder / "fruit3_detector.engine"):
        raise ValueError("Frozen detector engine provenance failed")
    info["detector_artifact_sha256"] = detector_meta["engine_sha256"]
    info["detector_source_sha256"] = detector_meta["checkpoint_sha256"]
    return info


def fusion_backend(folder, checkpoint, canvas):
    if canvas == "native":
        return None
    from engine import Engine

    return lambda: Engine(folder / "fusion.engine")


def runtime(method, track, checkpoint, canvas, folder):
    if canvas == "native":
        return rp.Runtime(method, track, checkpoint)
    provider = (
        fusion_backend(folder, checkpoint, canvas) if method == "proposed" else None
    )
    from handoff import DeviceRuntime

    rt = DeviceRuntime(method, track, checkpoint, provider() if provider else None)
    if track == "fruit":
        from detector_engine import DetectorEngine

        rt.fast.inference = DetectorEngine(
            folder, rp.ROOT / "assets/weights/fruit3_detector.pt"
        )
    return rt

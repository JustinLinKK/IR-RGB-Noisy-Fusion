from pathlib import Path
import gzip
import json
import os
import platform
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import replay as rp
from replay import io
import torch

METHODS = ["proposed", "original_dvn", "classical", "ir_only", "postech_clean_reference"]
ARMS = {"A_all_3": ("all", "full"), "B_retained_3": ("retained", "full"),
        "C_retained_2": ("retained", "restricted")}
EXPECTED = {"proposed": "a071a5227522628abea6c3b3c6a33c431ce5944b9f83fdbea6f5ab28b410d546",
            "detector": "0f79470118b6581c42b555d3e9dc45a9a73092a33220830dbd61156ee6c4626f"}


def packed(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    temp.replace(path)


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def freeze(out, name, data):
    path = out / name
    if path.exists() and io.read(path) != data:
        raise RuntimeError(f"Existing {name} differs; use a fresh output folder")
    if not path.exists():
        io.write(path, data)
    return io.sha(path)


def setup():
    io.setup()
    if platform.machine() != "aarch64" or not Path("/etc/nv_tegra_release").exists() or not torch.cuda.is_available():
        raise RuntimeError("Run the experiment on a CUDA-enabled NVIDIA Jetson")


def protocol(bundle, out):
    import deployment
    from importlib.metadata import version
    from ultralytics.utils import nms, ops
    from ultralytics.engine import predictor
    from ultralytics.models.yolo.detect import predict
    checkpoint = rp.ROOT / "assets/weights/proposed.pt"
    weights = rp.verify_weights(checkpoint)
    assert all(weights[k] == v for k, v in EXPECTED.items())
    meta = io.read(bundle / "manifest.json")
    assert meta["evaluation_counts"] == {"apple":50,"orange":17,"banana":45}
    assert meta["condition"] == "no_light" and meta["partition"] == "evaluation"
    assert len(meta["samples"]) == len({s["id"] for s in meta["samples"]}) == 112
    assert io.CLASSES == ["apple", "orange", "banana"]
    for s in meta["samples"]:
        assert s["condition"] == "no_light" and s["content"] == "fruit"
        assert s["stratum_class"] in io.CLASSES
        assert [io.CLASSES[a["class_id"]] for a in s["annotation"]["annotations"]] == [s["stratum_class"]]
    dirs = [HERE.parent.parent / "ir_fusion_denoise", HERE.parent,
            rp.ROOT / "assets/vendor/dvn/model"]
    paths = [p for d in dirs for p in sorted(d.glob("*.py"))]
    spec = {"weights": weights, "engines": deployment.assets(rp.ROOT / "jetson_build", checkpoint),
            "condition": "no_light", "partition": "evaluation", "methods": METHODS, "noise_cases": io.CASES,
            "manifest_sha256": io.sha(bundle / "manifest.json"), "source_counts": meta["evaluation_counts"],
            "gallery_ids": meta["gallery_ids"], "gallery_selection": meta["gallery_rule"],
            "native_detector": "frozen PyTorch FP16; stock square 640 letterbox; one shared head per method/input",
            "arms": {k:list(v) for k,v in ARMS.items()}, "retained_source_classes": ["apple","banana"],
            "restricted_output_ids": [0,2], "suppressed_channel_index": 5, "renormalize": False,
            "nms": {"score_floor": .001, "iou": .7, "class_aware": True, "multi_label": False, "max_det":300},
            "metrics": "release score-ranked 101-point AP over supported GT classes, per-image top 100; confidence .25, IoU .50; release ignore regions",
            "localization": "score-ranked class-independent one-to-one matching at IoU .50 and score .25; confusion matrix includes missed/background; same release ignore semantics and top 100",
            "timing": {"geometry":"640x480", "workload":"all retained 95 x 4 cases", "engine":"final proposed + FP16 detector",
                       "batch":1,"order":"shuffle seed dark-ablation-timing-v1, cycle to completion",
                       "arm_order":["full","restricted","restricted","full","full","restricted"],
                       "warmup":8,"minimum_seconds_per_trial":60,"trials_per_arm":3,"schedule":"bounded one-frame CPU lookahead"},
            "clean_control": "POSTECH reference read once per source; duplicated detections for each noise case",
            "dependencies": {p.relative_to(rp.ROOT).as_posix():io.sha(p) for p in paths},
            "detector_dependency_sha256": {m.__name__:io.sha(Path(m.__file__)) for m in (nms,ops,predictor,predict)},
            "packages":{k:version(k) for k in ("torch","torchvision","ultralytics","numpy")},
            "experiment_sources":{p.name:io.sha(p) for p in sorted(HERE.glob("*.py")) if p.name in
                                  {"common.py","head.py","prepare.py","native.py"}}}
    return freeze(out, "protocol.json", spec)

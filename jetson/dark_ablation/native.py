"""Run the native-size class ablation on the Jetson, atomically saving complete pairs."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from common import METHODS, freeze, io, packed, protocol, rp, setup
from head import check, postprocess, scores_from
from benchmark import env
from ir_fusion_denoise import metrics
import numpy as np
import torch


@torch.inference_mode()
def predict_once(predictor, rgb, check_stock):
    pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    bgr = np.ascontiguousarray(pixels[..., ::-1])
    image = predictor.preprocess([bgr])
    raw = scores_from(predictor.inference(image))
    full = postprocess(raw, image.shape[2:], pixels.shape[:2])
    restricted = postprocess(raw, image.shape[2:], pixels.shape[:2], True)
    if check_stock:
        ref = predictor.postprocess(raw, image, [bgr])[0].boxes.data.cpu().tolist()
        assert full == [{"class_id":int(v[5]),"score":v[4],"bbox":v[:4]} for v in ref]
    assert all(v["class_id"] in (0, 2) for v in restricted)
    return {"output_pixel_sha256": metrics.phash(rgb), "detector_rgb8_sha256": metrics.phash(pixels),
            "predictions":{"full":full, "restricted":restricted}}, pixels


def run(bundle, out):
    setup()
    digest = protocol(bundle, out)
    freeze(out, "head_tests.json", check())
    if not (out / "environment_native.json").exists():
        io.write(out / "environment_native.json", env())
    meta = io.read(bundle / "manifest.json")
    gallery = {ident:name for name,ident in meta["gallery_ids"].items()}
    items = defaultdict(list)
    for item in rp.frames(bundle, "fruit", "native"):
        items[item["sample"]["id"]].append(item)
    checkpoint = rp.ROOT / "assets/weights/proposed.pt"
    proposed = rp.Runtime("proposed", "fruit", checkpoint)
    proposed.detect(np.zeros((480, 640, 3), dtype=np.float32))  # initialize stock predictor outside evaluation
    predictor = proposed.detector.predictor
    assert not predictor.model.end2end and predictor.args.conf == .001 and predictor.args.iou == .7
    dvn = rp.Runtime("original_dvn","nonfruit",checkpoint)
    classical = rp.Runtime("classical","nonfruit",checkpoint)
    source_shapes_checked = set()
    for n_pair, (ident, seq) in enumerate(items.items(), start=1):
        path = out / "pairs" / (ident + ".json.gz")
        if path.exists():
            from common import unpack
            prior = unpack(path)
            assert prior["protocol_sha256"] == digest and set(prior["cases"]) == set(io.CASES)
            for record in prior.get("gallery_sha256", {}).items():
                assert io.sha(out / record[0]) == record[1]
            continue
        sample = seq[0]["sample"]
        result = {"protocol_sha256": digest, "id": ident, "source_group": sample["source_group"],
                  "source_hashes":sample["hashes"], "native_hw": list(seq[0]["native_hw"]),
                  "cases": {}, "gallery_sha256":{}}
        ref = io.image(bundle / sample["files"]["postech_reference"]).astype(np.float32)/255
        teacher_record, teacher_pixels = predict_once(predictor, ref, True)
        for item in seq:
            r, ir, _, _ = rp.decode(item)
            case = item["key"].rsplit("/",1)[1]
            results = {}
            result["cases"][case] = {"input_pixel_sha256":{"rgb":metrics.phash(r),"nir":metrics.phash(ir)},
                                     "methods":results}
            sh = tuple(ir.shape)
            for method in METHODS:
                if method == "postech_clean_reference":
                    record, pixels = teacher_record, teacher_pixels
                else:
                    if method == "proposed": fused = proposed.fuse(r, ir)
                    elif method == "original_dvn": fused = dvn.fuse(r, ir)
                    elif method == "classical": fused = classical.fuse(r, ir)
                    else: fused = np.repeat(ir[..., None], 3, axis=2)
                    assert fused.shape == r.shape and np.isfinite(fused).all()
                    record, pixels = predict_once(predictor, fused, sh not in source_shapes_checked)
                    source_shapes_checked.add(sh)
                results[method] = record
                if ident in gallery:
                    rel = Path("gallery") / gallery[ident] / case / (method + ".png")
                    io.png(out / rel, pixels)
                    result["gallery_sha256"][rel.as_posix()] = io.sha(out / rel)
        packed(path, result)
        if n_pair % 5 == 0 or n_pair == len(items):
            print(datetime.now(timezone.utc).isoformat(), "completed", n_pair, "/", len(items), flush=True)
    io.write(out / "native_complete.json", {"protocol_sha256":digest, "complete":True, "pairs":len(items)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.bundle, args.out)

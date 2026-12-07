#!/usr/bin/env python3
"""Compare native Jetson quality receipts to the released workstation replay."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics
import sys
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--quality", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sys.path.insert(0, str(a.release))
    from ir_fusion_denoise import io, metrics

    run = io.read(a.quality / "summary.json")
    blob = json.loads(gzip.decompress((a.quality / "frames.json.gz").read_bytes()))
    if run["canvas"] != "native" or run["manifest_sha256"] != io.sha(
        a.bundle / "manifest.json"
    ):
        raise ValueError(
            "Cross-device comparison requires native geometry and matching input manifest"
        )
    assets = {
        Path(v["path"]).name: v["sha256"]
        for v in io.read(a.release / "assets/manifest.json")["weights"]
    }
    if (
        run["weights"]["proposed"] != assets["proposed.pt"]
        or run["weights"]["detector"] != assets["fruit3_detector.pt"]
    ):
        raise ValueError(
            "The native Jetson checkpoint or detector differs from the release archive"
        )
    manifest = io.read(a.bundle / "manifest.json")
    samples = {x["id"]: x for x in manifest["samples"]}
    archive = a.release / "results/frozen_predictions.zip"
    expected = io.read(a.release / "results/frozen_archive.json")["sha256"]
    if io.sha(archive) != expected:
        raise ValueError("Frozen prediction archive hash mismatch")
    pix = defaultdict(list)
    quality = defaultdict(list)
    pred = defaultdict(dict)
    labels = {}
    records = {}
    with zipfile.ZipFile(archive) as z:
        for track, rows in blob.items():
            for key, jetson in rows.items():
                ident, case = key.split("/")
                if ident not in records:
                    path = f"results/frozen/own_results/{ident}.json"
                    records[ident] = json.loads(z.read(path))
                row = next(
                    x
                    for x in records[ident]["results"]
                    if x["method"] == "proposed" and x["noise_case"] == case
                )
                if row["input_hashes"] != jetson["input_sha256"]:
                    raise ValueError("Release and Jetson input pixels differ: " + key)
                pix[track].append(row["output_pixel_sha256"] == jetson["pixel_sha256"])
                if track == "fruit":
                    labels[key] = samples[ident]["annotation"]
                    pred["release_workstation_batch8"][key] = row["predictions"]
                    for k, v in jetson["predictions"].items():
                        pred[k][key] = v
                else:
                    quality["release_workstation_batch8"].append(row["quality"])
                    for k, v in jetson["quality"].items():
                        quality[k].append(v)
    io.write(
        a.out,
        {
            "weights": run["weights"],
            "canvas": "native",
            "release_archive_sha256": expected,
            "bundle_manifest_sha256": run["manifest_sha256"],
            "all_input_hashes_exact": True,
            "unchanged_fused_output_hashes": {
                k: {"exact": sum(bits), "total": len(bits)} for k, bits in pix.items()
            },
            "fruit_detection": {
                k: metrics.detection(labels, v) for k, v in pred.items()
            },
            "nonfruit_quality": {
                k: {
                    f: statistics.mean(q[f] for q in qs if q[f] is not None)
                    for f in ("psnr", "ssim", "edge_error", "mse")
                }
                for k, qs in quality.items()
            },
        },
    )


if __name__ == "__main__":
    main()

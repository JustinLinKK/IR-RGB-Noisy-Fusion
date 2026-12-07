#!/usr/bin/env python3
"""Check the stated deployment tolerances on matching camera tuning inputs."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quality_dir", type=Path)
    args = parser.parse_args()
    report = json.loads((args.quality_dir / "summary.json").read_text())
    if not report["complete"] or report["partition"] != "tune":
        raise ValueError("Qualification requires a completed tuning-partition receipt")
    fruit = report["aggregate"]["fruit"]["all"]
    nonfruit = report["aggregate"]["nonfruit"]["all"]
    limits = {"map50_loss_points": 0.5, "psnr_loss_db": 0.2, "ssim_loss": 0.005}
    comparisons = {}
    for reference in ("release_amp", "fp32_fusion"):
        comparisons[reference] = {
            "map50_loss_points": 100
            * (fruit[reference]["map50"] - fruit["deployed"]["map50"]),
            "psnr_loss_db": nonfruit[reference]["psnr"] - nonfruit["deployed"]["psnr"],
            "ssim_loss": nonfruit[reference]["ssim"] - nonfruit["deployed"]["ssim"],
        }
    passed = all(
        loss <= limits[key]
        for group in comparisons.values()
        for key, loss in group.items()
    )
    result = {
        "passed": passed,
        "criteria": comparisons,
        "thresholds": limits,
        "proposed_sha256": report["weights"]["proposed"],
    }
    (args.quality_dir / "gate.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))
    if not passed:
        raise SystemExit(3)


if __name__ == "__main__":
    main()

"""Verify the native accuracy and timing receipts and bind released artifacts by digest."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import statistics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def verify(release, out):
    src = Path(__file__).resolve().parent
    native = read(out / "native_receipt.json")
    spec = read(out / "protocol.json")
    cohort = read(out / "cohort_manifest.json.gz")
    assert native["protocol_sha256"] == sha(out / "protocol.json")
    assert native["predictions_sha256"] == sha(out / "predictions.json.gz")
    assert native["metrics_sha256"] == sha(out / "metrics.json")
    assert native["cohort_sha256"] == sha(out / "cohort_manifest.json.gz")
    assert native["scorer_sha256"] == sha(src / "summarize.py")
    assert native["metrics_code_sha256"] == sha(release / "ir_fusion_denoise/metrics.py")
    for filename, expected in spec["experiment_sources"].items():
        assert sha(src / filename) == expected, filename
    for filename, expected in spec["dependencies"].items():
        assert sha(release / filename) == expected, filename
    assert sha(release / "assets/weights/proposed.pt") == spec["weights"]["proposed"]
    assert sha(release / "assets/weights/fruit3_detector.pt") == spec["weights"]["detector"]
    assert sha(release / "assets/weights/dvn_original.pth") == spec["weights"]["original_dvn"]
    input_check = read(out / "archive_input_check.json")
    assert input_check["both_actual_input_pixel_hashes_match_every_case"] and input_check["observations"] == 448
    records = read(out / "predictions.json.gz")
    assert len(records) == native["pairs"] == 112
    for row in records.values():
        for filename, expected in row["gallery_sha256"].items():
            assert sha(out / filename) == expected
    timing = out / "timing"
    schedule = read(timing / "protocol.json")
    summary = read(timing / "summary.json")
    assert schedule["protocol_sha256"] == native["protocol_sha256"]
    assert schedule["timing_script_sha256"] == sha(src / "timing.py")
    assert schedule["head_sha256"] == sha(src / "head.py")
    assert schedule["benchmark_sha256"] == sha(release / "jetson/benchmark.py")
    assert summary["timing_protocol_sha256"] == sha(timing / "protocol.json")
    expected_keys = {s["id"] + "/" + case for s in cohort["samples"] if s["stratum_class"] != "orange"
                     for case in spec["noise_cases"]}
    keys = schedule["frame_order"]
    assert len(keys) == len(expected_keys) == 380 and set(keys) == expected_keys
    rows = summary["trials"]
    assert [r["mode"] for r in rows] == schedule["arm_order"] == spec["timing"]["arm_order"]
    assert len(list(timing.glob("trial_*.json.gz"))) == 6
    for trial in rows:
        raw = read(timing / f"trial_{trial['trial']}_{trial['mode']}.json.gz")
        assert raw["timing_protocol_sha256"] == summary["timing_protocol_sha256"]
        assert raw["elapsed_s"] == trial["elapsed_s"] and raw["elapsed_s"] >= 60
        assert len(raw["rows"]) == raw["frames"] == trial["frames"]
        assert abs(trial["fps"] - raw["frames"] / raw["elapsed_s"]) < 1e-10
        assert [x["key"] for x in raw["rows"]] == keys * (raw["frames"] // len(keys))
    for mode in ("full", "restricted"):
        rates = [r["fps"] for r in rows if r["mode"] == mode]
        assert len(rates) == 3 and statistics.median(rates) == summary["modes"][mode]["median_fps"]
    receipt = {"complete":True, "native_protocol_sha256":native["protocol_sha256"],
               "timing_protocol_sha256":summary["timing_protocol_sha256"],
               "trials":len(rows), "total_timed_frames":sum(r["frames"] for r in rows),
               "code_sha256":{p.name:sha(p) for p in sorted(src.glob("*.py"))},
               "artifacts_sha256":{p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*"))
                                  if p.is_file() and "pairs" not in p.relative_to(out).parts
                                  and p.name != "verification.json" and not p.name.endswith(".tmp")}}
    dest = out / "verification.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    temp.replace(dest)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    print(verify(args.release,args.out)["total_timed_frames"], "timed completions verified")

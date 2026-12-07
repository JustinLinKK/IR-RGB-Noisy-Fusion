"""Time the fixed retained-dark workload in both output modes using the release processing loop."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import random
import statistics
import subprocess

from common import HERE, freeze, io, packed, protocol, rp, setup, unpack
from head import mask_orange, scores_from
import benchmark
import deployment
import numpy as np
import torch


def run(bundle, out):
    setup()
    digest = protocol(bundle, out)
    spec = io.read(out / "protocol.json")["timing"]
    dest = out / "timing"
    seq = [item for item in rp.frames(bundle, "fruit", "640x480") if item["sample"]["stratum_class"] in ("apple","banana")]
    assert len(seq) == 380
    random.Random("dark-ablation-timing-v1").shuffle(seq)
    keys = [x["key"] for x in seq]
    cfg = {"protocol_sha256": digest, "frame_order": keys,
           "timing_script_sha256":io.sha(HERE / "timing.py"), "head_sha256":io.sha(HERE / "head.py"),
           "benchmark_sha256":io.sha(HERE.parent / "benchmark.py"), **spec}
    timing_hash = freeze(dest, "protocol.json", cfg)
    if not (dest / "environment_start.json").exists():
        io.write(dest / "environment_start.json", benchmark.env())
    checkpoint = rp.ROOT / "assets/weights/proposed.pt"
    rt = deployment.runtime("proposed", "fruit", checkpoint, "640x480", rp.ROOT / "jetson_build")
    engine = rt.fast.inference
    def restricted(image):
        return mask_orange(scores_from(engine(image)))
    trials = []
    log = dest / ("telemetry_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".log")
    with log.open("w") as stream:
        stats = subprocess.Popen(["tegrastats", "--interval","1000"], stdout=stream, stderr=subprocess.STDOUT)
        try:
            for idx, mode in enumerate(spec["arm_order"]):
                path = dest / f"trial_{idx}_{mode}.json.gz"
                if not path.exists():
                    rt.fast.inference = engine if mode == "full" else restricted
                    benchmark.warm(rt, seq, spec["warmup"])
                    result = benchmark.trial(rt, seq, "overlap", spec["minimum_seconds_per_trial"])
                    result.update(mode=mode, trial=idx, timing_protocol_sha256=timing_hash,
                                  ended_utc=datetime.now(timezone.utc).isoformat())
                    packed(path, result)
                result = unpack(path)
                assert result["timing_protocol_sha256"] == timing_hash
                assert result["elapsed_s"] >= 60 and result["frames"] % len(keys) == 0
                assert [x["key"] for x in result["rows"]] == keys * (result["frames"] // len(keys))
                row = {k:result[k] for k in ("trial","mode","fps","frames","elapsed_s","ended_utc")}
                lat = [x["latency_ms"] for x in result["rows"]]
                row["latency_ms_p50"], row["latency_ms_p95"] = map(float, np.percentile(lat, [50,95]))
                trials.append(row)
                print(row,flush=True)
        finally:
            stats.terminate()
            stats.wait(timeout=10)
    summaries = {}
    for mode in ("full","restricted"):
        rows = [t for t in trials if t["mode"] == mode]
        fps = [t["fps"] for t in rows]
        summaries[mode] = {"median_fps":statistics.median(fps), "min_fps":min(fps), "max_fps":max(fps),
                           "total_frames":sum(t["frames"] for t in rows),
                           "median_trial_latency_p50_ms":statistics.median(t["latency_ms_p50"] for t in rows),
                           "median_trial_latency_p95_ms":statistics.median(t["latency_ms_p95"] for t in rows)}
    io.write(dest / "environment_end.json", benchmark.env())
    io.write(dest / "summary.json", {"complete":True,"timing_protocol_sha256":timing_hash,"trials":trials,"modes":summaries})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.bundle, args.out)

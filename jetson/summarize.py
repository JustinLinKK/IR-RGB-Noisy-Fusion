#!/usr/bin/env python3
"""Summarize completed trial receipts without averaging per-frame FPS."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
import statistics
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    data = args.run
    spec = json.loads((data / "protocol.json").read_text())
    schedule = json.loads((data / "schedule.json").read_text())
    receipt = json.loads((data / "complete.json").read_text())
    if not receipt["complete"] or len(schedule) != receipt["trials"]:
        raise ValueError("Incomplete run")
    trials = defaultdict(list)
    for rep, m, track, mode in schedule:
        path = data / "trials" / f"{rep:02d}_{m}_{track}_{mode}.json.gz"
        d = json.loads(gzip.decompress(path.read_bytes()))
        keys = spec["frame_keys"][track]
        if (
            len(d["rows"]) != d["frames"]
            or [r["key"] for r in d["rows"]] != keys * (d["frames"] // len(keys))
            or d["elapsed_s"] < spec["seconds"]
            or (rep, m, track, mode)
            != (d["repeat"], d["method"], d["track"], d["mode"])
        ):
            raise ValueError("Incomplete or inconsistent receipt: " + str(path))
        trials[m, track, mode].append(d)
    summary = []
    repeats = []
    for (m, t, mode), records in sorted(trials.items()):
        frames = sum(x["frames"] for x in records)
        duration = sum(x["elapsed_s"] for x in records)
        all_rows = [r for x in records for r in x["rows"]]
        lat = [r["latency_ms"] for r in all_rows]
        per_run = [x["fps"] for x in records]
        row = {
            "method": m,
            "track": t,
            "mode": mode,
            "batch": spec["batch"],
            "canvas": spec["canvas"],
            "repeats": len(records),
            "frames": frames,
            "elapsed_s": duration,
            "pooled_fps": frames / duration,
            "repeat_fps_min": min(per_run),
            "repeat_fps_max": max(per_run),
            "repeat_fps_sd": statistics.stdev(per_run) if len(per_run) > 1 else None,
            "latency_p50_ms": float(np.percentile(lat, 50)),
            "latency_p95_ms": float(np.percentile(lat, 95)),
            "cpu_core_equivalents": sum(
                x["cpu_core_equivalents"] * x["elapsed_s"] for x in records
            )
            / duration,
        }
        for k in [
            "decode_normalize_ms",
            "ready_wait_ms",
            "fusion_host_span_ms",
            "detector_and_sync_ms",
        ]:
            row["mean_" + k] = statistics.mean(r[k] for r in all_rows)
        if t == "fruit":
            for k in sorted(all_rows[0]["yolo_stage_ms"]):
                row["yolo_" + k + "_ms"] = statistics.mean(
                    r["yolo_stage_ms"][k] for r in all_rows
                )
        summary.append(row)
        for x in records:
            delays = [r["latency_ms"] for r in x["rows"]]
            repeats.append(
                {
                    "method": m,
                    "track": t,
                    "mode": mode,
                    "repeat": x["repeat"],
                    "frames": x["frames"],
                    "elapsed_s": x["elapsed_s"],
                    "fps": x["fps"],
                    "p50_ms": float(np.percentile(delays, 50)),
                    "p95_ms": float(np.percentile(delays, 95)),
                }
            )
    for rows, name in [(summary, "summary"), (repeats, "repeat_summary")]:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (data / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (data / "summary.json").write_text(
        json.dumps(
            {
                "weights": spec["weights"],
                "backend": spec["backend"],
                "summary": summary,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print((data / "summary.csv").read_text())


if __name__ == "__main__":
    main()

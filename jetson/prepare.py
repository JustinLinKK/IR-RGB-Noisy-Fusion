#!/usr/bin/env python3
"""Select reproducible paired camera inputs and carry their native labels into replay."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--release", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partition", choices=["tune", "evaluation"], default="tune")
    parser.add_argument("--per-stratum", type=int, default=3)
    parser.add_argument(
        "--tracks",
        nargs="+",
        choices=["fruit", "nonfruit"],
        default=["fruit", "nonfruit"],
    )
    args = parser.parse_args()
    if args.per_stratum < 1:
        parser.error("--per-stratum must be positive")
    root = args.release
    dataset = root / "data/v11"
    ann = {r["id"]: r for r in rows(dataset / "annotations.jsonl")}
    split = {r["id"]: r for r in rows(root / "configs/camera_split.jsonl")}
    groups = defaultdict(list)
    for r in rows(dataset / "pairs.jsonl"):
        s = split[r["id"]]
        if s["partition"] == args.partition and r["content"] in args.tracks:
            key = (r["content"], r["condition"], s["class_name"] or "")
            groups[key].append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    selected = []
    for key, records in sorted(groups.items()):
        records.sort(
            key=lambda r: hashlib.sha256(
                ("jetson-replay-v1|" + r["id"]).encode()
            ).hexdigest()
        )
        for r in records[: args.per_stratum]:
            ident = r["id"]
            paths = {}
            hashes = {}
            for field, digest in [
                ("rgb", r["image_hashes"]["rgb"]),
                ("nir", r["image_hashes"]["ir"]),
                ("valid_mask", r["image_hashes"]["valid"]),
                ("postech_reference", r["reference_sha256"]),
            ]:
                source = dataset / r[field]
                target = args.out / field / (ident + ".png")
                if sha(source) != digest:
                    raise ValueError(f"Input mismatch for {ident} {field}")
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
                paths[field] = target.relative_to(args.out).as_posix()
                hashes[field] = digest
            if r["content"] == "fruit" and ident not in ann:
                raise ValueError("Missing fruit annotation for " + ident)
            selected.append(
                {
                    "id": ident,
                    "condition": r["condition"],
                    "content": r["content"],
                    "stratum_class": key[2],
                    "files": paths,
                    "hashes": hashes,
                    "annotation": ann.get(ident),
                }
            )
    shutil.copyfile(
        root / "configs/noise_profile.json", args.out / "noise_profile.json"
    )
    info = {
        "schema": 1,
        "partition": args.partition,
        "per_stratum": args.per_stratum,
        "source_pairs_sha256": sha(dataset / "pairs.jsonl"),
        "source_annotations_sha256": sha(dataset / "annotations.jsonl"),
        "source_splits_sha256": sha(root / "configs/camera_split.jsonl"),
        "noise_profile_sha256": sha(args.out / "noise_profile.json"),
        "samples": selected,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Prepared",
        len(selected),
        "native pairs across",
        len(groups),
        "available strata.",
    )


if __name__ == "__main__":
    main()

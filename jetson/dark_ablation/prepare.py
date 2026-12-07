"""Prepare the no-light v11 fruit evaluation bundle and preregister two gallery IDs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

NAMES = ["apple", "orange", "banana"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(path):
    return {row["id"]: row for row in map(json.loads, path.read_text().splitlines())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.release, args.out
    out.mkdir(parents=True, exist_ok=True)
    dataset = root / "data/v11"
    source = {"pairs": dataset / "pairs.jsonl", "annotations": dataset / "annotations.jsonl",
              "splits": root / "configs/camera_split.jsonl", "noise_profile": root / "configs/noise_profile.json"}
    pairs, annotations, splits = (index(source[k]) for k in ("pairs", "annotations", "splits"))
    rows = []
    all_dark = Counter()
    for ident, pair in sorted(pairs.items()):
        split = splits[ident]
        if (pair["content"], pair["condition"]) != ("fruit", "no_light"):
            continue
        annotation = annotations[ident]
        name = split["class_name"]
        assert name == annotation["class_name"]
        all_dark[name] += 1
        if split["partition"] != "evaluation":
            continue
        assert annotation["annotations"] and all(NAMES[b["class_id"]] == name for b in annotation["annotations"])
        paths, digests = {}, {}
        for key, original in [("rgb", "rgb"), ("nir", "ir")]:
            src = dataset / pair[key]
            dest = out / key / (ident + ".png")
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dest)
            digests[key] = sha(dest)
            assert digests[key] == pair["image_hashes"][original] == annotation["source_image_hashes"][original]
            paths[key] = dest.relative_to(out).as_posix()
        ref = out / "postech_reference" / (ident + ".png")
        ref.parent.mkdir(exist_ok=True)
        shutil.copyfile(dataset / pair["postech_reference"], ref)
        digests["postech_reference"] = sha(ref)
        assert digests["postech_reference"] == pair["reference_sha256"] == annotation["reference_sha256"]
        paths["postech_reference"] = ref.relative_to(out).as_posix()
        rows.append({"id": ident, "content": "fruit", "condition": "no_light", "stratum_class": name,
                     "source_group": split["source_group"], "source_recording": split["source_recording"],
                     "annotation": annotation, "files": paths, "hashes": digests})
    counts = Counter(r["stratum_class"] for r in rows)
    assert counts == {"apple": 50, "orange": 17, "banana": 45}, counts
    assert all_dark == {"apple": 75, "orange": 17, "banana": 165}, all_dark
    exemplars = {name: min((r["id"] for r in rows if r["stratum_class"] == name),
                           key=lambda ident: hashlib.sha256(("dark-ablation-gallery-v1|" + ident).encode()).digest())
                 for name in ("apple", "banana")}
    shutil.copyfile(source["noise_profile"], out / "noise_profile.json")
    manifest = {"partition": "evaluation", "condition": "no_light", "selection": "all matching v11 fruit pairs",
                "all_dark_counts_including_diagnostic": dict(all_dark), "evaluation_counts": dict(counts),
                "gallery_rule": "first SHA256(dark-ablation-gallery-v1|id) ascending within each retained class",
                "gallery_ids": exemplars, "samples": rows,
                **{f"source_{k}_sha256": sha(v) for k, v in source.items()},
                "noise_profile_sha256": sha(source["noise_profile"])}
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    tmp.replace(out / "manifest.json")
    print(counts, exemplars, sha(out / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()

"""Score the three native dark ablation arms from saved detections on CPU."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np

from common import ARMS, HERE, METHODS, io, packed, unpack
from ir_fusion_denoise import metrics


def classify_boxes(targets, predictions):
    names = [*io.CLASSES, "background"]
    matrix = {gt:{p:0 for p in names} for gt in names}
    ious = []
    ignored = 0
    for key in sorted(targets):
        ann = targets[key]
        boxes = ann["annotations"]
        remaining = set(range(len(boxes)))
        ordered = sorted(predictions[key], key=lambda p:-p["score"])[:100]
        for p in ordered:
            if p["score"] < .25:
                continue
            pred_name = names[p["class_id"]]
            iou, _ = metrics.overlap(p["bbox"], [b["bbox"] for b in boxes])
            match = next((i for i in np.argsort(-iou) if i in remaining and iou[i] + 1e-9 >= .5), None)
            if match is not None:
                matrix[names[boxes[match]["class_id"]]][pred_name] += 1
                ious.append(float(iou[match]))
                remaining.remove(match)
            else:
                _, ioa = metrics.overlap(p["bbox"], [r["bbox"] for r in ann.get("ignore_regions",[])])
                if len(ioa) and max(ioa) >= .5 and (not len(iou) or max(iou) < .1):
                    ignored += 1
                else:
                    matrix["background"][pred_name] += 1
        for i in remaining:
            matrix[names[boxes[i]["class_id"]]]["background"] += 1
    localized = len(ious)
    correct = sum(matrix[name][name] for name in io.CLASSES)
    misses = sum(matrix[gt]["background"] for gt in io.CLASSES)
    fp = sum(matrix["background"].values())
    return {"gt_rows_pred_columns":matrix, "matched":localized, "correct_class_among_matched":correct,
            "wrong_class_among_matched":localized-correct,"missed":misses,"extra":fp,"ignored25":ignored,
            "recall25":localized / max(1,localized+misses),"precision25":localized / max(1,localized+fp),
            "class_accuracy_given_match":correct / localized if localized else None,
            "median_matched_iou":float(np.median(ious)) if ious else None}


def summarize(bundle, out):
    meta = io.read(bundle / "manifest.json")
    digest = io.sha(out / "protocol.json")
    spec = io.read(out / "protocol.json")
    assert io.sha(bundle / "manifest.json") == spec["manifest_sha256"]
    assert io.read(out / "native_complete.json")["complete"]
    samples = {s["id"]:s for s in meta["samples"]}
    if (out / "pairs").is_dir():
        records = {ident:unpack(out / "pairs" / (ident + ".json.gz")) for ident in samples}
    else:
        records = unpack(out / "predictions.json.gz")
    assert set(records) == set(samples)
    for ident, row in records.items():
        assert row["protocol_sha256"] == digest and row["id"] == ident and set(row["cases"]) == set(io.CASES)
        assert row["source_hashes"] == samples[ident]["hashes"]
        for case in io.CASES:
            m = row["cases"][case]["methods"]
            assert set(m) == set(METHODS)
            assert m["postech_clean_reference"] == row["cases"]["original"]["methods"]["postech_clean_reference"]
            for mode in m.values():
                assert all(p["class_id"] in (0,2) for p in mode["predictions"]["restricted"])
        for rel, sha in row["gallery_sha256"].items():
            assert io.sha(out / rel) == sha
    agg = {}
    for arm, (subset, mode) in ARMS.items():
        included = [i for i,s in samples.items() if subset == "all" or s["stratum_class"] != "orange"]
        assert len(included) == (112 if subset == "all" else 95)
        agg[arm] = {}
        for method in METHODS:
            entry = {}
            for case in [*io.CASES, "pooled"]:
                selected = io.CASES if case == "pooled" else [case]
                gt, pred = {}, {}
                for ident in included:
                    for n in selected:
                        key = ident + "/" + n
                        gt[key] = samples[ident]["annotation"]
                        pred[key] = records[ident]["cases"][n]["methods"][method]["predictions"][mode]
                scored = metrics.detection(gt,pred)
                scored["localization"] = loc = classify_boxes(gt,pred)
                assert loc["matched"] + loc["missed"] == scored["gt"]
                assert loc["matched"] + loc["extra"] == scored["tp25"] + scored["fp25"]
                assert loc["ignored25"] == scored["ignored25"]
                entry[case] = scored
            agg[arm][method] = entry
        print("Scored", arm, len(included), flush=True)
    changes = {}
    retained = [ident for ident, sample in samples.items() if sample["stratum_class"] != "orange"]
    for method in METHODS:
        changes[method] = {}
        for key in [*io.CASES, "pooled"]:
            cells = io.CASES if key == "pooled" else [key]
            compared = [records[i]["cases"][case]["methods"][method]["predictions"] for i in retained for case in cells]
            def at_threshold(rows):
                return [r for r in rows if r["score"] >= .25]
            changes[method][key] = {"source_case_observations":len(compared),
                "changed_at_detector_floor":sum(p["full"] != p["restricted"] for p in compared),
                "changed_at_score25":sum(at_threshold(p["full"]) != at_threshold(p["restricted"]) for p in compared)}
    io.write(out / "paired_output_changes.json", changes)
    packed(out / "predictions.json.gz", records)
    packed(out / "cohort_manifest.json.gz", meta)
    io.write(out / "metrics.json", agg)
    io.write(out / "native_receipt.json", {"complete":True,"protocol_sha256":digest,
             "scorer_sha256":io.sha(HERE / "summarize.py"),
             "metrics_code_sha256":io.sha(Path(metrics.__file__)),
             "metrics_sha256":io.sha(out / "metrics.json"),
             "predictions_sha256":io.sha(out / "predictions.json.gz"),
             "cohort_sha256":io.sha(out / "cohort_manifest.json.gz"),
             "gallery_pngs_checked":sum(len(row["gallery_sha256"]) for row in records.values()),
             "pairs":len(records),"unique_pairs_by_class":dict(Counter(s["stratum_class"] for s in samples.values()))})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    summarize(args.bundle,args.out)

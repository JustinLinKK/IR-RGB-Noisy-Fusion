"""Recover the two native evidence crops from the camera videos and verify v11 IR."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

SAMPLE = "video_2026-12-05_18-55-19_777616__f0000495__fruit_black_v9__context_v9"
VISIBLE_CONTEXT_XYWH = (449, 493, 294, 227)


def crop_frame(path, index, box):
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, pixels = capture.read()
    finally:
        capture.release()
    if not success:
        raise ValueError(f"Unable to decode frame {index} of {path}")
    x, y, width, height = box
    return pixels[y:y + height, x:x + width]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True, help="Folder of original camera recording directories")
    parser.add_argument("--dataset", type=Path, required=True, help="Released data/v11 directory")
    parser.add_argument("--out", type=Path, required=True, help="Destination for the two cropped PNG files")
    args = parser.parse_args()
    with (args.dataset / "pairs.jsonl").open() as manifest:
        row = next(item for item in map(json.loads, manifest) if item["id"] == SAMPLE)
    frame = row["source_ir_frame"]
    recording = args.recordings / row["source_recording"]
    with_ir = crop_frame(recording / "ir_raw.avi", frame, row["crop_xywh"])
    with_rgb = crop_frame(recording / "rgb_raw.avi", frame, VISIBLE_CONTEXT_XYWH)
    released = cv2.imread(str(args.dataset / row["nir"]), cv2.IMREAD_GRAYSCALE)
    if not np.array_equal(cv2.cvtColor(with_ir, cv2.COLOR_BGR2GRAY), released):
        raise ValueError("Cropped raw IR and release differ after BGR2GRAY")
    args.out.mkdir(parents=True, exist_ok=True)
    crops = [("source_rgb_context.png", with_rgb), ("source_ir_color_crop.png", with_ir)]
    for name, crop in crops:
        dest = args.out / name
        if not cv2.imwrite(str(dest), crop, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise OSError(f"Unable to write {dest}")
        file_digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        pixel_digest = hashlib.sha256(crop.tobytes()).hexdigest()
        print(f"{name}  PNG SHA-256 {file_digest}  BGR pixel SHA-256 {pixel_digest}")


if __name__ == "__main__":
    main()

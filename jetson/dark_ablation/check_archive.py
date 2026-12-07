"""Check the actual Jetson native inputs and clean-control pixels against the frozen workstation archive."""
import argparse
import json
from pathlib import Path
import zipfile
from common import io, unpack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive = args.release / "results/frozen_predictions.zip"
    expected = io.read(args.release / "results/frozen_archive.json")["sha256"]
    assert io.sha(archive) == expected
    actual = unpack(args.out / "predictions.json.gz")
    protocol = io.read(args.out / "protocol.json")
    weights = {row["path"]:row["sha256"] for row in io.read(args.release / "assets/manifest.json")["weights"]}
    assert weights["assets/weights/proposed.pt"] == protocol["weights"]["proposed"]
    assert weights["assets/weights/fruit3_detector.pt"] == protocol["weights"]["detector"]
    observations = 0
    with zipfile.ZipFile(archive) as z:
        for ident, pair in actual.items():
            ref = json.loads(z.read(f"results/frozen/own_results/{ident}.json"))
            assert ref["partition"] == "evaluation" and ref["condition"] == "no_light"
            assert ref["source_hashes"]["rgb"] == pair["source_hashes"]["rgb"]
            assert ref["source_hashes"]["ir"] == pair["source_hashes"]["nir"]
            assert ref["reference_sha256"] == pair["source_hashes"]["postech_reference"]
            frozen = {(r["noise_case"],r["method"]):r for r in ref["results"]}
            for case, cell in pair["cases"].items():
                assert frozen[case,"proposed"]["input_hashes"] == cell["input_pixel_sha256"]
                assert frozen["original","postech_reference"]["output_pixel_sha256"] == cell["methods"]["postech_clean_reference"]["output_pixel_sha256"]
                observations += 1
    io.write(args.out / "archive_input_check.json", {"release_archive_sha256":expected,"sources":len(actual),
            "observations":observations,"both_actual_input_pixel_hashes_match_every_case":True,
            "all_clean_reference_pixel_hashes_match":True, "all_original_file_hashes_match":True})


if __name__ == "__main__":
    main()

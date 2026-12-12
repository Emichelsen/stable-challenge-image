"""Check an evaluation report against the recorded Appendix E results."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="output of compare_resnet_fusion.py")
    args = parser.parse_args()
    expected = json.loads((Path(__file__).parent / "results/appendix_e.json").read_text())
    actual = json.loads(args.report.read_text())
    if actual["development_images"] != expected["development_images"]:
        raise SystemExit("Development set size differs from the recorded experiment")
    if actual["results"] != expected["results"]:
        raise SystemExit("Results differ from the recorded experiment; inspect before drawing conclusions")
    print("Matched all Appendix E counts and gained/lost comparisons on 138 images.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Print percentiles of tracker-track pT for each sample."""

import argparse
from pathlib import Path

import awkward as ak
import numpy as np
import uproot
import yaml

TREE = "deepMuonRecoNtuplizer/tree"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-c", "--config", type=Path, required=True, help="YAML list of {path, label}"
    )
    parser.add_argument(
        "-q",
        "--quantile",
        type=float,
        nargs="+",
        default=[95],
        help="percentiles in [0, 100]",
    )
    args = parser.parse_args()

    for sample in yaml.safe_load(args.config.read_text()):
        track_pt = uproot.open(f"{sample['path']}:{TREE}")["track_pt"].array()
        values = np.percentile(ak.flatten(track_pt), args.quantile)
        print(sample["label"])
        for q, value in zip(args.quantile, values):
            print(f"  {q:g}%: {value:.3f} GeV")


if __name__ == "__main__":
    main()

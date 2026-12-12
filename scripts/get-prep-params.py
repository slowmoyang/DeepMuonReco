"""
Compute the MinMaxScaling ranges used in configs/dataset/*.yaml.

Follows the preprocessing in those configs: tracker tracks are restricted to
good tracks (track_is_good_track) and SignedLog1p is applied to their
kinematics (everything but charge) before taking the min/max.

The printed input_min/input_max are rounded outward to 3 decimals. When
writing them into a config, the convention so far is to set direction
cosines to [-1, +1] and to make hit ranges symmetric (max of |min|, |max|).

usage: python scripts/get-prep-params.py /path/to/dataset/train.h5
"""

import argparse
import math
from pathlib import Path

import h5py
import numpy as np

SPEC = {
    "tracker_track": ("track", ["px", "py", "pz", "vx", "vy", "vz", "charge"]),
    "dt_segment": ("dt_seg", ["pos_x", "pos_y", "pos_z", "dir_x", "dir_y", "dir_z"]),
    "csc_segment": ("csc_seg", ["pos_x", "pos_y", "pos_z", "dir_x", "dir_y", "dir_z"]),
    "gem_segment": ("gem_seg", ["pos_x", "pos_y", "pos_z", "dir_x", "dir_y", "dir_z"]),
    "rpc_hit": ("rpc_hit", ["pos_x", "pos_y", "pos_z"]),
    "gem_hit": ("gem_hit", ["pos_x", "pos_y", "pos_z"]),
}

# tracker track features that SignedLog1p is applied to
LOG_FEATURES = {"px", "py", "pz", "vx", "vy", "vz"}


def signed_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def read(file: h5py.File, key: str, slicing: slice) -> np.ndarray:
    """Read a chunk of a jagged branch and flatten it into one array."""
    dataset = file[key]
    assert isinstance(dataset, h5py.Dataset)
    return np.concatenate(dataset[slicing])


def compute_ranges(
    file: h5py.File, prefix: str, features: list[str], chunk_size: int
) -> tuple[int, dict[str, float], dict[str, float]]:
    dataset = file[f"{prefix}_{features[0]}"]
    assert isinstance(dataset, h5py.Dataset)
    num_events = len(dataset)
    lo = {each: math.inf for each in features}
    hi = {each: -math.inf for each in features}
    num_objects = 0

    for start in range(0, num_events, chunk_size):
        slicing = slice(start, min(start + chunk_size, num_events))

        mask = None
        if prefix == "track":
            mask = read(file, "track_is_good_track", slicing).astype(bool)

        for each in features:
            x = read(file, f"{prefix}_{each}", slicing).astype(np.float64)
            if mask is not None:
                x = x[mask]
            if each == features[0]:
                num_objects += x.size
            if prefix == "track" and each in LOG_FEATURES:
                x = signed_log1p(x)
            if x.size > 0:
                lo[each] = min(lo[each], float(x.min()))
                hi[each] = max(hi[each], float(x.max()))

    return num_objects, lo, hi


def fmt(values: list[float]) -> str:
    return "[" + ", ".join(f"{each:+.3f}" for each in values) + "]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="HDF5 file, e.g. the training set")
    parser.add_argument("--chunk-size", type=int, default=10_000)
    args = parser.parse_args()

    with h5py.File(args.path, "r") as file:
        print(f"# {args.path}")
        for key, (prefix, features) in SPEC.items():
            num_objects, lo, hi = compute_ranges(
                file=file, prefix=prefix, features=features, chunk_size=args.chunk_size
            )
            print(f"\n{key}:  # {num_objects} objects")
            if num_objects == 0:
                print("  # no objects found: disable this input (null)")
                continue
            print(f"  # features: {features}")
            print(
                f"  input_min: {fmt([math.floor(lo[f] * 1e3) / 1e3 for f in features])}"
            )
            print(
                f"  input_max: {fmt([math.ceil(hi[f] * 1e3) / 1e3 for f in features])}"
            )


if __name__ == "__main__":
    main()

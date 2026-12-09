#!/usr/bin/env python
"""Plot tracker-track kinematics and per-event object multiplicities."""

import argparse
from pathlib import Path

import h5py
import hist
import matplotlib.pyplot as plt
import mplhep as mh
import numpy as np

STEP = 10_000  # events read at once

# branch -> axis of its values
KINEMATICS = {
    "track_pt": hist.axis.Regular(100, 0.1, 1000, transform=hist.axis.transform.log, name="track_pt", label=r"Track $p_{T}$ [GeV]"),
    "track_eta": hist.axis.Regular(90, -4.5, 4.5, name="track_eta", label=r"Track $\eta$"),
    "track_phi": hist.axis.Regular(64, -np.pi, np.pi, name="track_phi", label=r"Track $\phi$"),
}

# branch -> axis of its length per event
MULTIPLICITIES = {
    "track_pt": hist.axis.Regular(120, 0, 12000, name="n_track", label="Number of tracker tracks"),
    "dt_seg_rawid": hist.axis.Regular(80, 0, 80, name="n_dt_seg", label="Number of DT segments"),
    "csc_seg_rawid": hist.axis.Regular(150, 0, 150, name="n_csc_seg", label="Number of CSC segments"),
    "gem_seg_rawid": hist.axis.Regular(60, 0, 60, name="n_gem_seg", label="Number of GEM segments"),
    "rpc_hit_rawid": hist.axis.Regular(80, 0, 80, name="n_rpc_hit", label="Number of RPC hits"),
    "gem_hit_rawid": hist.axis.Regular(100, 0, 1000, name="n_gem_hit", label="Number of GEM hits"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, required=True, help="HDF5 dataset")
    parser.add_argument("-o", "--output", type=Path, required=True, help="output directory")
    args = parser.parse_args()

    kinematics = {branch: hist.Hist(axis) for branch, axis in KINEMATICS.items()}
    multiplicities = {branch: hist.Hist(axis) for branch, axis in MULTIPLICITIES.items()}

    with h5py.File(args.input) as file:
        for start in range(0, len(file["track_pt"]), STEP):
            for branch, h in kinematics.items():
                h.fill(np.concatenate(file[branch][start : start + STEP]))
            for branch, h in multiplicities.items():
                h.fill([len(each) for each in file[branch][start : start + STEP]])

    mh.style.use("CMS")
    args.output.mkdir(parents=True, exist_ok=True)
    for h in [*kinematics.values(), *multiplicities.values()]:
        for yscale in ["linear", "log"]:
            fig, ax = plt.subplots()
            mh.histplot(h, ax=ax)
            if h.axes[0].name == "track_pt":
                ax.set_xscale("log")
            ax.set_yscale(yscale)
            ax.set_ylabel("Entries")
            mh.cms.text("Internal", ax=ax)
            fig.savefig(args.output / f"{h.axes[0].name}_{yscale}.png")
            plt.close(fig)


if __name__ == "__main__":
    main()

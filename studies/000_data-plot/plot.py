#!/usr/bin/env python
"""Plot tracker-track kinematics and per-event object multiplicities."""

import argparse
from pathlib import Path

import awkward as ak
import hist
import matplotlib.pyplot as plt
import mplhep as mh
import numpy as np
import uproot
import yaml

TREE = "deepMuonRecoNtuplizer/tree"

# branch -> axis of its values
KINEMATICS = {
    "track_pt": hist.axis.Regular(
        100,
        0.1,
        1000,
        transform=hist.axis.transform.log,
        name="track_pt",
        label=r"Track $p_{T}$ [GeV]",
    ),
    "track_eta": hist.axis.Regular(
        90, -4.5, 4.5, name="track_eta", label=r"Track $\eta$"
    ),
    "track_phi": hist.axis.Regular(
        64, -np.pi, np.pi, name="track_phi", label=r"Track $\phi$"
    ),
}

# branch -> axis of its length per event, with half-integer edges so no count sits on an edge
MULTIPLICITIES = {
    "track_pt": hist.axis.Regular(
        120, -0.5, 12000 - 0.5, name="n_track", label="Number of tracker tracks"
    ),
    "dt_seg_rawid": hist.axis.Regular(
        80, -0.5, 80 - 0.5, name="n_dt_seg", label="Number of DT segments"
    ),
    "csc_seg_rawid": hist.axis.Regular(
        150, -0.5, 150 - 0.5, name="n_csc_seg", label="Number of CSC segments"
    ),
    "gem_seg_rawid": hist.axis.Regular(
        60, -0.5, 60 - 0.5, name="n_gem_seg", label="Number of GEM segments"
    ),
    "rpc_hit_rawid": hist.axis.Regular(
        80, -0.5, 80 - 0.5, name="n_rpc_hit", label="Number of RPC hits"
    ),
    "gem_hit_rawid": hist.axis.Regular(
        100, -0.5, 1000 - 0.5, name="n_gem_hit", label="Number of GEM hits"
    ),
}


def fill(path: str) -> dict[str, hist.Hist]:
    """Fill the histograms of one ROOT file, keyed by axis name."""
    kinematics = {branch: hist.Hist(axis) for branch, axis in KINEMATICS.items()}
    multiplicities = {
        branch: hist.Hist(axis) for branch, axis in MULTIPLICITIES.items()
    }

    for events in uproot.iterate(
        f"{path}:{TREE}", KINEMATICS.keys() | MULTIPLICITIES.keys(), step_size="1 GB"
    ):
        for branch, h in kinematics.items():
            h.fill(ak.flatten(events[branch]))
        for branch, h in multiplicities.items():
            h.fill(ak.num(events[branch]))

    return {h.axes[0].name: h for h in [*kinematics.values(), *multiplicities.values()]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-c", "--config", type=Path, required=True, help="YAML list of {path, label}"
    )
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="output directory"
    )
    args = parser.parse_args()

    samples = yaml.safe_load(args.config.read_text())
    hists = {sample["label"]: fill(sample["path"]) for sample in samples}

    mh.style.use("CMS")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in [
        axis.name for axis in [*KINEMATICS.values(), *MULTIPLICITIES.values()]
    ]:
        for yscale in ["linear", "log"]:
            fig, ax = plt.subplots()
            for label, h in hists.items():
                mh.histplot(h[name], density=True, yerr=False, label=label, ax=ax)
            if name == "track_pt":
                ax.set_xscale("log")
            ax.set_yscale(yscale)
            ax.set_ylabel("Normalised to unity")
            ax.legend(loc="upper right")
            mh.yscale_legend(ax, soft_fail=True)
            mh.cms.text("Internal", ax=ax)
            fig.savefig(args.output / f"{name}_{yscale}.png", bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    main()

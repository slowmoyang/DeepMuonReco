#!/usr/bin/env python
"""Plot tracker-track kinematics and per-event object multiplicities."""

import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import awkward as ak
import hist
import matplotlib.pyplot as plt
import mplhep as mh
import numpy as np
import uproot

DATA_ROOT = Path("/users/hep/joshin/store/deepmuonreco/dataset")
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "logs" / "000_data-plot"

DATASETS = {
    "sim-phase2-d110-v001": "Phase-2 sim. (muon gun, PU200)",
    "sim-run3-singlemu-v001": "Run 3 sim. (muon gun)",
    "data-run3-muon0-2024cde-v001": "Run 3 data (Muon0, 2024CDE)",
}

# branch -> axis of its values
KINEMATICS = {
    "track_pt": hist.axis.Regular(100, 0.1, 1000, transform=hist.axis.transform.log, name="track_pt", label=r"Track $p_{T}$ [GeV]"),
    "track_eta": hist.axis.Regular(90, -4.5, 4.5, name="track_eta", label=r"Track $\eta$"),
    "track_phi": hist.axis.Regular(64, -np.pi, np.pi, name="track_phi", label=r"Track $\phi$"),
}

# branch -> axis of its length per event
MULTIPLICITIES = {
    "track_pt": hist.axis.Regular(120, 0, 12000, name="n_track", label="Number of tracker tracks"),
    "dt_seg_rawid": hist.axis.Integer(0, 80, name="n_dt_seg", label="Number of DT segments"),
    "csc_seg_rawid": hist.axis.Integer(0, 150, name="n_csc_seg", label="Number of CSC segments"),
    "gem_seg_rawid": hist.axis.Integer(0, 60, name="n_gem_seg", label="Number of GEM segments"),
    "rpc_hit_rawid": hist.axis.Integer(0, 80, name="n_rpc_hit", label="Number of RPC hits"),
    "gem_hit_rawid": hist.axis.Regular(100, 0, 1000, name="n_gem_hit", label="Number of GEM hits"),
}


def fill(dataset: str) -> dict[str, hist.Hist]:
    """Fill the histograms of one dataset, cached as a pickle."""
    cache = OUTPUT_DIR / f"{dataset}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())

    kinematics = {branch: hist.Hist(axis) for branch, axis in KINEMATICS.items()}
    multiplicities = {branch: hist.Hist(axis) for branch, axis in MULTIPLICITIES.items()}

    tree = f"{DATA_ROOT / dataset / 'train.root'}:deepMuonRecoNtuplizer/tree"
    for events in uproot.iterate(tree, KINEMATICS.keys() | MULTIPLICITIES.keys(), step_size="1 GB"):
        for branch, h in kinematics.items():
            h.fill(ak.flatten(events[branch]))
        for branch, h in multiplicities.items():
            h.fill(ak.num(events[branch]))

    hists = {h.axes[0].name: h for h in [*kinematics.values(), *multiplicities.values()]}
    cache.write_bytes(pickle.dumps(hists))
    return hists


def plot(hists: dict[str, dict[str, hist.Hist]], name: str, yscale: str) -> plt.Figure:
    """Overlay histogram `name` of each dataset, normalised to unit area."""
    fig, ax = plt.subplots()
    for label, h in hists.items():
        mh.histplot(h[name], density=True, yerr=False, label=label, ax=ax)
    if name == "track_pt":
        ax.set_xscale("log")
    ax.set_yscale(yscale)
    ax.set_ylabel("Normalised to unity")
    ax.legend(fontsize="small")
    mh.cms.text("Internal", ax=ax)
    return fig


def main():
    mh.style.use("CMS")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor() as pool:
        hists = dict(zip(DATASETS.values(), pool.map(fill, DATASETS)))

    for name in [axis.name for axis in [*KINEMATICS.values(), *MULTIPLICITIES.values()]]:
        for yscale in ["linear", "log"]:
            fig = plot(hists, name, yscale)
            fig.savefig(OUTPUT_DIR / f"{name}_{yscale}.png")
            plt.close(fig)


if __name__ == "__main__":
    main()

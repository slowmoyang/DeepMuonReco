"""Plot signal efficiency and background rejection rate vs tracker track pT."""

import argparse
from functools import cache
from pathlib import Path

import h5py as h5
import matplotlib.pyplot as plt
import mplhep as mh
import numpy as np
from hist import Hist
from omegaconf import OmegaConf
from rich_argparse import ArgumentDefaultsRichHelpFormatter

from muonly.utils.plot import Efficiency, save_figure

mh.style.use("CMS")

PT_BINS = np.geomspace(0.5, 100, 24)


@cache
def load_tracks(data_path: Path, target_key: str, is_good: bool):
    """Load pT and target of the tracker tracks, flattened in prediction order."""
    with h5.File(data_path, "r") as file:
        pt = np.concatenate(file["track_pt"][:])
        target = np.concatenate(file[target_key][:]).astype(bool)
        if is_good:
            good = np.concatenate(file["track_is_good_track"][:]).astype(bool)
            pt, target = pt[good], target[good]
    return pt, target


def load(pred_path: Path):
    """Load the scores of a prediction file with the pT and target of its tracks."""
    # <run_dir>/predictions/<checkpoint>/<split>.h5
    run_dir = pred_path.parents[2]
    config = OmegaConf.load(run_dir / "config.yaml")
    data_path = (
        Path(config.paths.data_root) / config.dataset.name / f"{pred_path.stem}.h5"
    )
    pt, target = load_tracks(
        data_path=data_path,
        target_key=config.dataset.tracker_track.target,
        is_good=config.dataset.tracker_track.is_good,
    )
    with h5.File(pred_path, "r") as file:
        score = np.concatenate(file["score"][:])
    assert len(score) == len(pt), f"{pred_path} does not match {data_path}"
    return run_dir.name, score, pt, target


def efficiency(pt: np.ndarray, passed: np.ndarray) -> Efficiency:
    h_den = Hist.new.Var(PT_BINS).Double().fill(pt)
    h_num = Hist.new.Var(PT_BINS).Double().fill(pt[passed])
    return Efficiency.from_hist(h_num=h_num, h_den=h_den)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=ArgumentDefaultsRichHelpFormatter
    )
    parser.add_argument(
        "predictions",
        type=Path,
        nargs="+",
        help="Prediction files, <run_dir>/predictions/<checkpoint>/<split>.h5",
    )
    parser.add_argument(
        "-w",
        "--working-points",
        type=float,
        nargs="+",
        default=[0.999, 0.9999],
        help="Overall signal efficiencies at which the thresholds are set",
    )
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = [load(each) for each in args.predictions]

    for wp in args.working_points:
        fig_sig, ax_sig = plt.subplots(layout="constrained")
        fig_bkg, ax_bkg = plt.subplots(layout="constrained")
        for label, score, pt, target in models:
            # a threshold that keeps at least `wp` of the signal tracks
            threshold = np.quantile(score[target], 1 - wp, method="lower")
            passed = score >= threshold
            print(
                f"{wp=} {label}: {threshold=:.6g}, "
                f"signal efficiency={passed[target].mean():.6f}, "
                f"background rejection rate={1 - passed[~target].mean():.6f}"
            )
            efficiency(pt[target], passed[target]).plot(
                ax=ax_sig, marker="o", ls="", label=label
            )
            efficiency(pt[~target], ~passed[~target]).plot(
                ax=ax_bkg, marker="o", ls="", label=label
            )

        ax_sig.set_ylabel(r"Signal Efficiency, $\epsilon_{sig}$")
        ax_bkg.set_ylabel(r"Background Rejection Rate, $1 - \epsilon_{bkg}$")
        for ax in (ax_sig, ax_bkg):
            ax.set_xscale("log")
            ax.set_xlabel(r"Tracker Track $p_{T}$ [GeV]")
            ax.legend(title=rf"$\epsilon_{{sig}}$ = {100 * wp:g}%")

        # no dots in the name: save_figure replaces the suffix
        tag = f"{wp:g}".replace(".", "p")
        save_figure(fig=fig_sig, path=args.output_dir / f"eff_sig_pt_wp-{tag}")
        save_figure(fig=fig_bkg, path=args.output_dir / f"rej_bkg_pt_wp-{tag}")
        plt.close("all")


if __name__ == "__main__":
    main()

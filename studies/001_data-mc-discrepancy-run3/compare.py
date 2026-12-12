#!/usr/bin/env python
"""Compare how a Run 3 model responds to simulation and to data.

Each sample joins the per-track scores written by scripts/predict.py with the
labels, kinematics and muon-system occupancy of the HDF5 file they were
predicted on. Score thresholds are frozen on one sample (the reference) at
several TPR targets and applied unchanged to every sample, as a fixed operating
point would be in production.
"""

import argparse
import json
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import mplhep as mh
import numpy as np
import yaml
from matplotlib.lines import Line2D
from scipy.stats import beta
from tabulate import tabulate

STUDY_DIR = Path(__file__).resolve().parent

# TPR targets at which thresholds are frozen on the reference sample
TARGET_TPRS = [0.99, 0.999, 0.9999]
# the targets that also get differential plots
DIFFERENTIAL_TPRS = [0.999, 0.9999]

# per-track key -> HDF5 branch, read for the good tracks only (the ones scored)
TRACK_BRANCHES = {
    "target": "track_is_trk_muon",
    "is_glb_muon": "track_is_glb_muon",
    "pt": "track_pt",
    "eta": "track_eta",
    "phi": "track_phi",
}

# per-event key -> HDF5 branch whose length is the count
EVENT_COUNTS = {
    "n_dt_seg": "dt_seg_rawid",
    "n_csc_seg": "csc_seg_rawid",
    "n_rpc_hit": "rpc_hit_rawid",
    "n_gem_hit": "gem_hit_rawid",
}

# Upper limits (exclusive) on the per-event counts of a low-occupancy event:
# the bulk (about 90%) of the Run 3 simulation, so that the samples can also be
# compared at simulation-like occupancy.
LOW_OCCUPANCY = {"n_dt_seg": 12, "n_csc_seg": 30, "n_rpc_hit": 20, "n_gem_hit": 30}

# key -> (bin edges, axis label, x scale); values outside the edges fall in the edge bins
VARIABLES = {
    "pt": (
        np.array([0.5, 0.7, 1, 1.5, 2, 3, 5, 7, 10, 20, 50, 100, 200]),
        r"Track $p_{T}$ [GeV]",
        "log",
    ),
    "eta": (np.linspace(-3, 3, 25), r"Track $\eta$", "linear"),
    "phi": (np.linspace(-np.pi, np.pi, 19), r"Track $\phi$", "linear"),
    "n_track": (np.arange(0, 801, 50), "Number of good tracker tracks", "linear"),
    "n_dt_seg": (np.arange(0, 27, 2), "Number of DT segments", "linear"),
    "n_csc_seg": (np.arange(0, 51, 5), "Number of CSC segments", "linear"),
    "n_rpc_hit": (np.arange(0, 66, 5), "Number of RPC hits", "linear"),
    # the first bin holds the events without GEM hits
    "n_gem_hit": (
        np.array([0, 1, 5, 10, 15, 20, 30, 40, 60, 80, 120, 160, 250, 400, 1000]),
        "Number of GEM hits",
        "symlog",
    ),
}

CLASSES = [("TrackerMuon", "-"), ("Other tracks", "--")]
MARKERS = ["o", "s", "D", "^"]
TARGET_MARKERS = {0.99: "^", 0.999: "o", 0.9999: "s"}


def load(prediction: Path, input: Path) -> tuple[dict, dict]:
    """Per-track arrays over the scored (good) tracks, and per-event counts."""
    with h5py.File(prediction) as file:
        score = file["score"][:]

    with h5py.File(input) as file:
        good = [each.astype(bool) for each in file["track_is_good_track"][:]]
        n_track = np.array([each.sum() for each in good])
        n_score = np.array([len(each) for each in score])
        if len(good) != len(score) or not np.array_equal(n_track, n_score):
            raise ValueError(
                f"{prediction} does not score the good tracks of {input}, "
                "event by event"
            )
        tracks = {
            key: np.concatenate([x[m] for x, m in zip(file[branch][:], good)])
            for key, branch in TRACK_BRANCHES.items()
        }
        events = {
            key: np.array([len(x) for x in file[branch][:]])
            for key, branch in EVENT_COUNTS.items()
        }

    events["n_track"] = n_track
    tracks["target"] = tracks["target"].astype(bool)
    tracks["is_glb_muon"] = tracks["is_glb_muon"].astype(bool)
    tracks["score"] = np.concatenate(score)

    event_index = np.repeat(np.arange(len(good)), n_track)
    events["n_positive"] = np.bincount(
        event_index[tracks["target"]], minlength=len(good)
    )
    for key, value in events.items():
        tracks[key] = value[event_index]

    return tracks, events


def clopper_pearson(k, n, cl: float = 0.6827) -> tuple[np.ndarray, np.ndarray]:
    """Central Clopper-Pearson interval of k / n."""
    k, n = np.asarray(k), np.asarray(n)
    alpha = 1 - cl
    lo = np.where(k == 0, 0.0, beta.ppf(alpha / 2, np.maximum(k, 1), n - k + 1))
    hi = np.where(k == n, 1.0, beta.ppf(1 - alpha / 2, k + 1, np.maximum(n - k, 1)))
    return lo, hi


def freeze_threshold(
    tracks: dict, tpr: float, selection: np.ndarray | None = None
) -> float:
    """Highest threshold whose TPR, passing at score >= threshold, is at least tpr.

    The TPR is that of the selected tracks, or of all tracks without a selection.
    """
    positive = tracks["target"]
    if selection is not None:
        positive = positive & selection
    positive = np.sort(tracks["score"][positive])
    return float(positive[int(np.floor((1 - tpr) * len(positive)))])


def is_low_occupancy(counts: dict) -> np.ndarray:
    """Whether each entry of counts, an event or a track, is in a low-occupancy event."""
    return np.logical_and.reduce(
        [counts[key] < limit for key, limit in LOW_OCCUPANCY.items()]
    )


def has_gem_hit(counts: dict) -> np.ndarray:
    """Whether each entry of counts, an event or a track, is in an event with GEM hits."""
    return counts["n_gem_hit"] > 0


# Event selections of the operating-point table: name -> (selection, or None for
# all events; whether a non-reference sample also gets its own threshold, frozen
# on the selection). Every data event has GEM hits, some simulated events have
# none.
EVENT_SELECTIONS = {
    "all": (None, True),
    "low occupancy": (is_low_occupancy, False),
    "with GEM hits": (has_gem_hit, True),
}


def operating_point(
    tracks: dict, threshold: float, selection: np.ndarray | None = None
) -> dict:
    """Rates of the tracks passing score >= threshold, among the selected tracks."""
    if selection is None:
        selection = np.ones(len(tracks["score"]), dtype=bool)
    passed = tracks["score"][selection] >= threshold
    target = tracks["target"][selection]
    is_glb_muon = tracks["is_glb_muon"][selection]
    n_positive = int(target.sum())
    n_lost = int((target & ~passed).sum())
    tpr_lo, tpr_hi = clopper_pearson(n_positive - n_lost, n_positive)
    return {
        "threshold": threshold,
        "tpr": 1 - n_lost / n_positive,
        "tpr_lo": float(tpr_lo),
        "tpr_hi": float(tpr_hi),
        "n_lost": n_lost,
        "n_positive": n_positive,
        "tpr_glb_muon": float(passed[target & is_glb_muon].mean()),
        "tpr_trk_only": float(passed[target & ~is_glb_muon].mean()),
        "tnr": float((~passed[~target]).mean()),
        "pass_fraction": float(passed.mean()),
    }


def summarize(
    samples: dict[str, tuple[dict, dict]], model: str, reference: str, output: Path
) -> dict:
    """Write and print the occupancy and operating-point tables."""

    occupancy = {}
    for label, (tracks, events) in samples.items():
        occupancy[label] = {
            "n_event": len(events["n_track"]),
            "n_good_track": len(tracks["score"]),
            "n_positive": int(tracks["target"].sum()),
            "prevalence": float(tracks["target"].mean()),
            "glb_muon_fraction_of_positives": float(
                tracks["is_glb_muon"][tracks["target"]].mean()
            ),
            **{f"mean_{key}": float(value.mean()) for key, value in events.items()},
            "low_occupancy_fraction": float(is_low_occupancy(events).mean()),
            "no_gem_hit_fraction": float((~has_gem_hit(events)).mean()),
        }

    thresholds = {
        tpr: freeze_threshold(samples[reference][0], tpr) for tpr in TARGET_TPRS
    }
    rows = []
    for tpr, threshold in thresholds.items():
        for label, (tracks, _) in samples.items():
            for events, (select, recalibrate) in EVENT_SELECTIONS.items():
                selection = None if select is None else select(tracks)
                row = {"target_tpr": tpr, "sample": label, "events": events}
                rows.append(
                    {
                        **row,
                        "threshold_from": "reference",
                        **operating_point(tracks, threshold, selection),
                    }
                )
                if recalibrate and label != reference:
                    own = freeze_threshold(tracks, tpr, selection)
                    rows.append(
                        {
                            **row,
                            "threshold_from": "own",
                            **operating_point(tracks, own, selection),
                        }
                    )

    summary = {
        "model": model,
        "reference": reference,
        "low_occupancy": LOW_OCCUPANCY,
        "occupancy": occupancy,
        "operating_points": rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=4) + "\n")

    occupancy_table = tabulate(
        [
            [
                label,
                o["n_event"],
                f"{o['mean_n_track']:.1f}",
                f"{o['mean_n_positive']:.2f}",
                f"{o['prevalence']:.2%}",
                f"{o['glb_muon_fraction_of_positives']:.1%}",
                *(f"{o[f'mean_{key}']:.1f}" for key in EVENT_COUNTS),
                f"{o['low_occupancy_fraction']:.1%}",
                f"{o['no_gem_hit_fraction']:.2%}",
            ]
            for label, o in occupancy.items()
        ],
        headers=[
            "Sample",
            "Events",
            "Good tracks / event",
            "TrackerMuons / event",
            "Prevalence",
            "Global muons among TrackerMuons",
            *(f"{key} / event" for key in EVENT_COUNTS),
            "Low-occupancy events",
            "Events without GEM hits",
        ],
        tablefmt="pipe",
    )
    operating_point_table = tabulate(
        [
            [
                f"{row['target_tpr']:.2%}",
                row["sample"],
                row["threshold_from"],
                row["events"],
                f"{row['threshold']:.6g}",
                f"{row['tpr']:.3%}",
                f"{row['n_lost']} / {row['n_positive']}",
                f"{row['tpr_glb_muon']:.3%}",
                f"{row['tpr_trk_only']:.3%}",
                f"{row['tnr']:.2%}",
                f"{row['pass_fraction']:.2%}",
            ]
            for row in rows
        ],
        headers=[
            "Target TPR",
            "Sample",
            "Threshold from",
            "Events",
            "Threshold",
            "TPR",
            "Lost / TrackerMuons",
            "TPR, global",
            "TPR, tracker-only",
            "TNR",
            "Sent to extrapolation",
        ],
        tablefmt="pipe",
    )
    limits = ", ".join(f"{key} < {limit}" for key, limit in LOW_OCCUPANCY.items())
    text = (
        f"Model: {model}\n\n"
        f"Reference sample: {reference}\n\n"
        f"Low-occupancy events: {limits}\n\n"
        f"## Occupancy\n\n{occupancy_table}\n\n"
        f"## Operating points\n\n{operating_point_table}\n"
    )
    (output / "summary.md").write_text(text)
    print(text)

    return thresholds


def header(ax, text: str) -> None:
    """Small text above the top right corner of ax, beside the CMS label."""
    ax.text(
        1,
        1.01,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize="x-small",
    )


def class_handles() -> list[Line2D]:
    return [
        Line2D([], [], color="black", linestyle=linestyle, label=name)
        for name, linestyle in CLASSES
    ]


def legend_labels(samples: dict, reference: str) -> list[str]:
    """Sample labels, with the reference of the thresholds marked."""
    return [
        f"{label} (reference)" if label == reference else label for label in samples
    ]


def sample_handles(
    samples: dict, reference: str, colors: list[str], marker: bool
) -> list[Line2D]:
    return [
        Line2D([], [], color=color, marker=each if marker else None, label=label)
        for label, color, each in zip(
            legend_labels(samples, reference), colors, MARKERS
        )
    ]


def plot_score(
    samples: dict,
    model: str,
    reference: str,
    thresholds: dict,
    colors: list,
    output: Path,
) -> None:
    # bin width 2^-7 is a multiple of the bfloat16 score grid, so no bin
    # holds more grid points than its neighbours
    edges = np.linspace(0, 1, 129)
    fig, ax = plt.subplots()
    for (tracks, _), color in zip(samples.values(), colors):
        for (_, linestyle), mask in zip(CLASSES, [tracks["target"], ~tracks["target"]]):
            counts, _ = np.histogram(tracks["score"][mask], edges)
            mh.histplot(
                counts / counts.sum(),
                edges,
                color=color,
                linestyle=linestyle,
                linewidth=2,
                ax=ax,
            )
    for tpr, threshold in thresholds.items():
        ax.axvline(threshold, color="gray", linestyle=":", linewidth=1)
        ax.text(
            threshold,
            0.55,
            f"TPR {tpr:.2%} ",
            transform=ax.get_xaxis_transform(),
            rotation=90,
            ha="right",
            va="bottom",
            fontsize="x-small",
            color="dimgray",
        )
    ax.set_xlim(0, 1)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1e2)
    ax.set_xlabel("Score")
    ax.set_ylabel("Fraction of tracks")
    ax.legend(
        handles=sample_handles(samples, reference, colors, marker=False)
        + class_handles(),
        loc="upper right",
        fontsize="small",
    )
    mh.cms.text("Internal", ax=ax)
    header(ax, model)
    fig.savefig(output / "score.png", bbox_inches="tight")
    plt.close(fig)


def roc(tracks: dict) -> tuple[np.ndarray, np.ndarray]:
    """TPR and TNR at every distinct score, passing at score >= threshold."""
    positive = np.sort(tracks["score"][tracks["target"]])
    negative = np.sort(tracks["score"][~tracks["target"]])
    thresholds = np.unique(tracks["score"])
    tpr = 1 - np.searchsorted(positive, thresholds, side="left") / len(positive)
    tnr = np.searchsorted(negative, thresholds, side="left") / len(negative)
    return tpr, tnr


def plot_roc(
    samples: dict,
    model: str,
    reference: str,
    thresholds: dict,
    colors: list,
    output: Path,
) -> None:
    fig, ax = plt.subplots()
    for tpr in thresholds:
        ax.axvline(1 - tpr, color="gray", linestyle=":", linewidth=1)
    curves = []
    for label, (tracks, _), color in zip(
        legend_labels(samples, reference), samples.values(), colors
    ):
        tpr, tnr = roc(tracks)
        curves += ax.plot(1 - tpr, tnr, color=color, linewidth=2, label=label)
        for target_tpr, threshold in thresholds.items():
            point = operating_point(tracks, threshold)
            ax.plot(
                1 - point["tpr"],
                point["tnr"],
                marker=TARGET_MARKERS[target_tpr],
                markersize=10,
                color=color,
                markeredgecolor="white",
                linestyle="none",
            )
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 1)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("1 - TPR")
    ax.set_ylabel("TNR")
    ax.legend(
        handles=curves
        + [
            Line2D(
                [],
                [],
                color="dimgray",
                marker=TARGET_MARKERS[tpr],
                markersize=10,
                linestyle="none",
                label=f"Reference threshold, TPR {tpr:.2%}",
            )
            for tpr in thresholds
        ],
        loc="lower right",
        fontsize="small",
    )
    mh.cms.text("Internal", ax=ax)
    header(ax, model)
    fig.savefig(output / "roc.png", bbox_inches="tight")
    plt.close(fig)


def draw_rate(ax, x, xerr, k, n, log: bool, **kwargs) -> None:
    """Draw k / n with 68% Clopper-Pearson intervals.

    On a log axis, a bin with k = 0 is drawn as an upper limit at the top of its
    interval.
    """
    valid = n > 0
    x, xerr, k, n = x[valid], xerr[:, valid], k[valid], n[valid]
    lo, hi = clopper_pearson(k, n)
    y = k / n
    measured = (k > 0) | (not log)
    ax.errorbar(
        x[measured],
        y[measured],
        yerr=[y[measured] - lo[measured], hi[measured] - y[measured]],
        xerr=xerr[:, measured],
        linestyle="none",
        **kwargs,
    )
    if log and (~measured).any():
        ax.errorbar(
            x[~measured],
            hi[~measured],
            yerr=0.5 * hi[~measured],
            xerr=xerr[:, ~measured],
            uplims=True,
            linestyle="none",
            markerfacecolor="none",
            **kwargs,
        )


def plot_differential(
    samples: dict,
    model: str,
    reference: str,
    key: str,
    tpr: float,
    threshold: float,
    colors: list,
    output: Path,
) -> None:
    edges, xlabel, xscale = VARIABLES[key]
    n_bin = len(edges) - 1
    if xscale == "log":
        centers = np.sqrt(edges[1:] * edges[:-1])
    else:
        centers = 0.5 * (edges[1:] + edges[:-1])
    xerr = np.stack([centers - edges[:-1], edges[1:] - centers])

    fig, (ax_ineff, ax_tnr, ax_pop) = plt.subplots(
        3,
        1,
        sharex=True,
        figsize=(10, 14),
        gridspec_kw=dict(height_ratios=[3, 2, 2.5], hspace=0.06),
    )
    for (tracks, _), color, marker in zip(samples.values(), colors, MARKERS):
        index = np.clip(np.digitize(tracks[key], edges) - 1, 0, n_bin - 1)
        target = tracks["target"]
        passed = tracks["score"] >= threshold

        n_positive = np.bincount(index[target], minlength=n_bin)
        n_negative = np.bincount(index[~target], minlength=n_bin)
        style = dict(color=color, marker=marker, markersize=8, linewidth=1.5)
        draw_rate(
            ax_ineff,
            centers,
            xerr,
            np.bincount(index[target & ~passed], minlength=n_bin),
            n_positive,
            log=True,
            **style,
        )
        draw_rate(
            ax_tnr,
            centers,
            xerr,
            np.bincount(index[~target & ~passed], minlength=n_bin),
            n_negative,
            log=False,
            **style,
        )
        for (_, linestyle), counts in zip(CLASSES, [n_positive, n_negative]):
            mh.histplot(
                counts / counts.sum(),
                edges,
                color=color,
                linestyle=linestyle,
                linewidth=2,
                ax=ax_pop,
            )

    ax_ineff.axhline(1 - tpr, color="gray", linestyle=":", linewidth=1)
    ax_ineff.set_yscale("log")
    # span at least two decades, so that the axis has labelled ticks
    lo, hi = ax_ineff.get_ylim()
    if hi / lo < 100:
        center = np.sqrt(lo * hi)
        ax_ineff.set_ylim(center / 10, center * 10)
    ax_ineff.set_ylabel("1 - TPR")
    ax_tnr.set_ylabel("TNR")
    ax_pop.set_ylabel("Fraction of tracks")
    if xscale == "symlog":
        ax_pop.set_xscale("symlog", linthresh=1, linscale=0.5)
    else:
        ax_pop.set_xscale(xscale)
    ax_pop.set_xlim(edges[0], edges[-1])
    # one legend for all panels, in the linear panel where it can be kept clear
    ax_pop.legend(
        handles=sample_handles(samples, reference, colors, marker=True)
        + class_handles(),
        loc="upper right",
        fontsize="small",
    )
    mh.yscale_legend(ax_pop, soft_fail=True)
    ax_pop.set_xlabel(f"{xlabel} (edge bins include overflow)")
    mh.cms.text("Internal", ax=ax_ineff)
    header(
        ax_ineff,
        f"{model}\nScore $\\geq$ {threshold:.4g}, reference TPR {tpr:.2%}",
    )
    fig.savefig(output / f"{key}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        required=True,
        help=(
            "YAML with the model's name and a list of samples "
            "{label, prediction, input, reference}"
        ),
    )
    parser.add_argument(
        "-o", "--output", type=Path, required=True, help="output directory"
    )
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    model = config["model"]
    references = [
        sample["label"] for sample in config["samples"] if sample.get("reference")
    ]
    if len(references) > 1:
        raise ValueError(f"more than one reference sample: {references}")
    reference = references[0] if references else config["samples"][0]["label"]

    samples = {
        sample["label"]: load(
            STUDY_DIR / sample["prediction"], STUDY_DIR / sample["input"]
        )
        for sample in config["samples"]
    }

    args.output.mkdir(parents=True, exist_ok=True)
    thresholds = summarize(samples, model, reference, args.output)

    mh.style.use("CMS")
    # colours and markers follow the order of the samples, not the reference
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    plot_score(samples, model, reference, thresholds, colors, args.output)
    plot_roc(samples, model, reference, thresholds, colors, args.output)
    for tpr in DIFFERENTIAL_TPRS:
        directory = args.output / f"tpr{str(tpr).replace('.', 'p')}"
        directory.mkdir(exist_ok=True)
        for key in VARIABLES:
            plot_differential(
                samples,
                model,
                reference,
                key,
                tpr,
                thresholds[tpr],
                colors,
                directory,
            )


if __name__ == "__main__":
    main()

"""Select the run of an experiment with the best TNR at TPR >= 99.99%."""

import argparse
import json
import math
import sys
from pathlib import Path


RESULT_RELPATH = Path("results/best/val/sas.json")
# The specificity-at-sensitivity records are ordered by requested TPR; the
# second-to-last one is the TPR >= 99.99% working point.
RECORD_INDEX = -2
EXPECTED_TPR = 0.9999


def load_record(path: Path) -> dict[str, float]:
    """Load the TPR >= 99.99% working point from one ``sas.json`` file."""
    with path.open() as stream:
        records = json.load(stream)

    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {path}")

    try:
        record = records[RECORD_INDEX]
    except IndexError as error:
        raise ValueError(f"Too few records in {path}") from error

    try:
        values = {
            key: float(record[key])
            for key in ("tpr_requested", "tpr", "tnr", "threshold")
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid TPR/TNR record in {path}: {record!r}") from error

    # Guard against a working-point list that no longer places TPR >= 99.99%
    # at RECORD_INDEX, which would silently compare the wrong metric.
    if not math.isclose(values["tpr_requested"], EXPECTED_TPR):
        raise ValueError(
            f"Expected tpr_requested={EXPECTED_TPR} at index {RECORD_INDEX} "
            f"of {path}, found {values['tpr_requested']}"
        )
    return values


def collect_runs(exp_dir: Path) -> list[tuple[Path, dict[str, float]]]:
    """Collect ``(run_dir, working_point)`` pairs, sorted by run name."""
    runs: list[tuple[Path, dict[str, float]]] = []
    for run_dir in sorted(path for path in exp_dir.iterdir() if path.is_dir()):
        result_path = run_dir / RESULT_RELPATH
        if not result_path.is_file():
            # Unfinished runs are normal in a live experiment directory.
            print(f"Skipping {run_dir}: missing {RESULT_RELPATH}", file=sys.stderr)
            continue
        runs.append((run_dir, load_record(result_path)))

    if not runs:
        raise ValueError(f"No run with {RESULT_RELPATH} found in {exp_dir}")
    return runs


def print_table(runs: list[tuple[Path, dict[str, float]]], best_dir: Path) -> None:
    """Render a ranked TPR/TNR table to stderr, keeping stdout pipe-friendly."""
    # Imported lazily so the default path stays stdlib-only and starts fast.
    from rich.console import Console
    from rich.table import Table

    table = Table(title=f"TNR at TPR >= {100 * EXPECTED_TPR:g}%")
    table.add_column("Run")
    table.add_column("TPR", justify="right")
    table.add_column("TNR", justify="right")
    table.add_column("Threshold", justify="right")

    for run_dir, values in sorted(runs, key=lambda item: item[1]["tnr"], reverse=True):
        is_best = run_dir == best_dir
        table.add_row(
            f"{run_dir.name} *" if is_best else run_dir.name,
            f"{values['tpr']:.6f}",
            f"{values['tnr']:.6f}",
            f"{values['threshold']:.6f}",
            style="bold green" if is_best else None,
        )

    Console(stderr=True).print(table)


def run(exp_dir: Path, verbose: bool, rich_output: bool) -> None:
    """Print the run directory with the highest TNR at TPR >= 99.99%."""
    if not exp_dir.is_dir():
        raise NotADirectoryError(f"Experiment directory does not exist: {exp_dir}")

    runs = collect_runs(exp_dir)
    # Runs are name-sorted, so ties resolve to the first name deterministically.
    best_dir, _ = max(runs, key=lambda item: item[1]["tnr"])

    if rich_output:
        print_table(runs, best_dir)
    elif verbose:
        for run_dir, values in sorted(
            runs, key=lambda item: item[1]["tnr"], reverse=True
        ):
            marker = "*" if run_dir == best_dir else " "
            print(f"{marker} {run_dir.name}\t{values['tnr']:.6f}", file=sys.stderr)

    print(best_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select the run with the highest TNR at TPR >= 99.99%."
    )
    parser.add_argument(
        "exp_dir",
        type=Path,
        help="Experiment directory containing run directories",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print all runs ranked by TNR to stderr",
    )
    parser.add_argument(
        "-r",
        "--rich",
        dest="rich_output",
        action="store_true",
        help="Print a rich table of TPR, TNR and threshold to stderr",
    )
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()

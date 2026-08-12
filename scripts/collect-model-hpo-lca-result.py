"""Collect latent-cross-attention HPO results into a CSV summary."""

import argparse
import csv
import json
import re
from pathlib import Path


DEFAULT_RUNS_DIR = Path("logs/model-hpo-lca")
RUN_NAME_PATTERN = re.compile(
    r"^D-(?P<model_dim>\d+)-Z-(?P<latent_dim>\d+)"
    r"-Lproc-(?P<num_processor_layers>\d+)"
    r"-Ldec-(?P<num_decoder_layers>\d+)$"
)
WORKING_POINTS = (
    (0.99, "tnr_tpr-0p99000"),
    (0.999, "tnr_tpr-0p99900"),
    (0.9999, "tnr_tpr-0p99990"),
    (0.99999, "tnr_tpr-0p99999"),
)
FIELDNAMES = (
    "run_name",
    "model_dim",
    "latent_dim",
    "num_processor_layers",
    "num_decoder_layers",
    *(column for _, column in WORKING_POINTS),
)


def load_tnr_values(path: Path) -> dict[str, float]:
    """Load required TNR working points from one ``sas.json`` file."""
    with path.open() as stream:
        records = json.load(stream)

    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON array in {path}")

    tnr_by_tpr: dict[float, float] = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f"Expected JSON objects in {path}")
        try:
            requested_tpr = float(record["tpr_requested"])
            tnr = float(record["tnr"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid TPR/TNR record in {path}: {record!r}") from error
        tnr_by_tpr[requested_tpr] = tnr

    values: dict[str, float] = {}
    for requested_tpr, column in WORKING_POINTS:
        if requested_tpr not in tnr_by_tpr:
            raise ValueError(f"Missing tpr_requested={requested_tpr} in {path}")
        values[column] = tnr_by_tpr[requested_tpr]
    return values


def collect_rows(runs_dir: Path) -> list[dict[str, str | int | float]]:
    """Collect result rows from run directories, sorted by run name."""
    rows: list[dict[str, str | int | float]] = []
    for run_dir in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        match = RUN_NAME_PATTERN.fullmatch(run_dir.name)
        if match is None:
            continue

        result_path = run_dir / "results" / "best" / "sas.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Missing result file: {result_path}")

        dimensions = {key: int(value) for key, value in match.groupdict().items()}
        rows.append(
            {
                "run_name": run_dir.name,
                **dimensions,
                **load_tnr_values(result_path),
            }
        )

    if not rows:
        raise ValueError(f"No matching HPO run directories found in {runs_dir}")
    return rows


def run(runs_dir: Path, output_path: Path | None) -> None:
    """Collect HPO metrics and write them to ``output_path``."""
    if not runs_dir.is_dir():
        raise NotADirectoryError(f"Run directory does not exist: {runs_dir}")

    if output_path is None:
        output_path = runs_dir / "summary.csv"

    rows = collect_rows(runs_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} runs to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect latent-cross-attention HPO results into a CSV file."
    )
    parser.add_argument(
        "runs_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help=f"Directory containing HPO runs (default: {DEFAULT_RUNS_DIR})",
    )
    parser.add_argument(
        "-o",
        "--output",
        dest="output_path",
        type=Path,
        help="Output CSV path (default: <runs_dir>/summary.csv)",
    )
    args = parser.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()

import logging
from collections.abc import Collection
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from torch import Tensor

__all__ = ["LearningCurveLogger", "LearningRateLogger"]

_logger = logging.getLogger(__name__)


class LearningCurveLogger:
    """Records the training and validation metrics of each epoch and plots them.

    After every epoch, it rewrites
        <output_dir>/learning-curve.csv  one row per epoch: epoch, train_<key>, and val_<key>
        <output_dir>/<key>.png           the train and val curves of each metric vs. the epoch
    so the curves can be inspected while the model is still training.
    """

    def __init__(
        self,
        output_dir: Path,
        log_scale_keys: Collection[str] = ("loss",),
    ) -> None:
        """
        Args:
            output_dir: the directory for the CSV and the plots
            log_scale_keys: the metrics whose curves are plotted on a log scale
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_scale_keys = set(log_scale_keys)
        self.records: list[dict[str, float]] = []

    def track(
        self,
        epoch: int,
        train: dict[str, float],
        val: dict[str, float],
    ) -> None:
        """
        Args:
            train: the training metrics of the epoch, e.g. {"loss": 0.5}. Empty for an epoch
                without training; its train columns are then NaN.
            val: the validation metrics of the epoch, e.g. {"loss": 0.6, "tnr_at_tpr_0p9999": 0.5}
        """
        record = {"epoch": epoch}
        record |= {f"train_{key}": value for key, value in train.items()}
        record |= {f"val_{key}": value for key, value in val.items()}
        self.records.append(record)

        # a metric missing from a record, e.g. the training loss of epoch 0, becomes NaN
        df = pd.DataFrame(self.records)

        csv_path = self.output_dir / "learning-curve.csv"
        df.to_csv(csv_path, index=False)
        _logger.debug(f"Wrote the learning curves to {csv_path}")

        # every column except "epoch" is "<split>_<key>"; dict.fromkeys drops duplicate keys
        metric_keys = dict.fromkeys(
            column.split("_", 1)[1] for column in df.columns if column != "epoch"
        )
        for key in metric_keys:
            self._plot(df, key)

    def _plot(self, df: pd.DataFrame, key: str) -> None:
        """Plots the train and val curves of one metric against the epoch."""
        fig = Figure(layout="constrained")
        ax = fig.subplots()

        for split in ("train", "val"):
            column = f"{split}_{key}"
            if column in df:
                ax.plot(df["epoch"], df[column], marker=".", label=split)

        if key in self.log_scale_keys:
            ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(key)
        ax.grid(alpha=0.3)
        ax.legend()

        fig.savefig(self.output_dir / f"{key}.png", dpi=150)


class LearningRateLogger:
    """Records the learning rate of every optimizer step and plots it.

    It buffers the learning rates in memory and, on flush(), appends the buffered rows to
        <output_dir>/learning-rate.csv  one row per step: step, epoch, lr
    and replots
        <output_dir>/learning-rate.png  the learning rate vs. the step
    """

    def __init__(self, output_dir: Path) -> None:
        """
        Args:
            output_dir: the directory for the CSV and the plot
        """
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "learning-rate.csv"
        self.buffer: list[dict[str, float]] = []
        # the first write overwrites a CSV left over from an earlier run, later writes append
        self._csv_started = False

    def track(self, step: int, epoch: int, lr: float | Tensor) -> None:
        """
        Args:
            step: the global step, counting from 1
            epoch: the epoch of the step
            lr: the learning rate the step used
        """
        if isinstance(lr, Tensor):
            lr = lr.item()
        self.buffer.append({"step": step, "epoch": epoch, "lr": float(lr)})

    def flush(self) -> None:
        """Appends the buffered learning rates to the CSV and replots all steps so far."""
        if not self.buffer:
            return

        pd.DataFrame(self.buffer).to_csv(
            self.csv_path,
            mode="a" if self._csv_started else "w",
            header=not self._csv_started,
            index=False,
        )
        _logger.debug(f"Wrote {len(self.buffer)} learning rates to {self.csv_path}")
        self._csv_started = True
        self.buffer.clear()

        self._plot(pd.read_csv(self.csv_path))

    def _plot(self, df: pd.DataFrame) -> None:
        """Plots the learning rate against the step."""
        fig = Figure(layout="constrained")
        ax = fig.subplots()

        ax.plot(df["step"], df["lr"])

        ax.set_xlabel("step")
        ax.set_ylabel("learning rate")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        ax.grid(alpha=0.3)

        fig.savefig(self.output_dir / "learning-rate.png", dpi=150)

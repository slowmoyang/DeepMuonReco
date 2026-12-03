# No Metric Tracking After Removing Aim

## Summary

[Aim](https://aimstack.io/) was removed from the project (dependency, imports
and all `aim_run.track(...)` calls in `scripts/train.py`). Nothing replaces it.
Training still runs and writes the same run directory, but metrics are no
longer recorded over time.

## What Was Lost

| Quantity | Before | Now |
| --- | --- | --- |
| Per-step train `loss`, `loss_base`, `loss_<aux>` | Tracked every step | Not recorded |
| Per-step learning rate | Tracked every step | Not recorded |
| Per-epoch validation metrics (`loss`, `loss_pt_*`, `tnr_at_tpr_0p9999`) | Tracked per epoch | One text line per epoch in `hydra.log` (`_logger.info(f"{global_state}: {val_result}")`) |
| Per-epoch score distribution (`dist_score`, signal vs background) | Tracked as an image | Removed (the histograms existed only for Aim) |
| Final best-checkpoint figures (`roc`, `eff_pt`, `rej_bkg_pt`) | Tracked as images, also saved to disk | Saved to disk only |
| Run config, system metrics, captured terminal output | Stored in the Aim run | Config still in `config.yaml`; the rest are not recorded |
| Comparing and filtering runs in the UI (`uv run aim up`) | Available | Not available |

## Impact

- There are no training curves to diagnose divergence, overfitting, the LR
  schedule, or the share of an auxiliary term in the total loss. The loss study
  (`docs/studies/260817_loss.md`) reads the aux share at the end of training
  "from Aim"; that procedure can't be repeated for new runs.
- Per-epoch validation history can only be recovered by parsing `hydra.log`.
- Existing Aim data (`logs/.aim`) and the Aim run hashes cited in study tables
  can only be opened if `aim` is installed separately, outside the project
  environment (e.g. `uvx aim up --repo logs`). `.aim` stays in `.gitignore` for
  that reason.

## Unaffected

- `config.yaml`, `checkpoints/best.pt` (selected on validation loss by
  `ModelCheckpoint`).
- `results/best/val/val.json`, `sas.json` and the ROC / efficiency / rejection
  plots.
- `scripts/select-model.py`, which reads `results/best/val/sas.json`.
- `memory.csv`, `cuda-memory.csv`, `model-summary.txt`.

## Possible Fixes (Not Done)

1. Write a `metrics.csv` or JSONL file in the run directory: one row per train
   step (loss components, lr) and one per validation epoch. This needs no new
   dependency.
2. Use TensorBoard through `torch.utils.tensorboard.SummaryWriter`, which also
   restores images such as `dist_score`. This needs the `tensorboard` package.
3. Add another tracker (e.g. MLflow) if a run-comparison UI is needed.

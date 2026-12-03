# No Metric Tracking After Removing Aim

- Status: resolved
- Date: 2026-12-03
- Code: `deb2455a` (feat: write learning curves and learning rate to CSV and plots)
- Resolution: `LearningCurveLogger` and `LearningRateLogger`
  (`src/muonly/callbacks/learning_curve.py`, adapted from stst) write the
  per-epoch metrics and the per-step learning rate to CSVs and plots in the run
  directory. No new dependency.

## Summary

[Aim](https://aimstack.io/) was removed from the project (dependency, imports
and all `aim_run.track(...)` calls in `scripts/train.py`). At first nothing
replaced it, so metrics were no longer recorded over time: the per-epoch
validation history was only in `hydra.log` text lines, and the training loss and
the learning rate were not recorded at all. The learning-curve CSVs now restore
the per-epoch history and the learning rate.

## Resolution

`scripts/train.py` writes to `logs/<exp>/<run>/learning-curves/`:

| File | Content |
| --- | --- |
| `learning-curve.csv` | One row per epoch, rewritten every epoch: `epoch`, the epoch means of the train `loss`, `loss_base`, `loss_<aux>`, and the val `loss`, `loss_pt_*`, `tnr_at_tpr_0p9999`. The train columns are empty at epoch 0, which only validates. |
| `<key>.png` | The train and val curves of each metric vs. the epoch. |
| `learning-rate.csv`, `learning-rate.png` | The learning rate of every step. |

The train `loss` includes the weighted aux terms, but the val `loss` is the base
criterion only. With an aux loss, compare the val `loss` with the train
`loss_base`.

## Before and After

| Quantity | With Aim | After removing Aim | Now |
| --- | --- | --- | --- |
| Train `loss`, `loss_base`, `loss_<aux>` | Every step | Not recorded | Epoch means in `learning-curve.csv` |
| Learning rate | Every step | Not recorded | Every step in `learning-rate.csv` |
| Val `loss`, `loss_pt_*`, `tnr_at_tpr_0p9999` | Every epoch | Text line in `hydra.log` | Every epoch in `learning-curve.csv` |
| Score distribution (`dist_score`, signal vs background) | Image every epoch | Removed | Not restored |
| Best-checkpoint figures (`roc`, `eff_pt`, `rej_bkg_pt`) | In Aim and on disk | On disk | On disk |
| System metrics, captured terminal output | In the Aim run | Not recorded | Not recorded (`memory.csv`, `cuda-memory.csv` and `hydra.log` cover part of it) |
| Comparing and filtering runs in a UI (`uv run aim up`) | Available | Not available | Not available |

## Remaining Limitations

These were not needed to close the issue. Revisit them if a study needs them.

- The train loss is recorded as epoch means, not per step. Add a per-step CSV
  if the epoch means hide a divergence.
- The per-epoch `dist_score` images are gone. TensorBoard
  (`torch.utils.tensorboard.SummaryWriter`, needs the `tensorboard` package)
  would bring back images.
- There is no UI to compare runs. Use `scripts/select-model.py`, or read the
  `learning-curve.csv` of several runs with pandas. Add MLflow or similar if a
  UI is needed.
- Old Aim data (`logs/.aim`) and the Aim run hashes cited in the study tables
  (e.g. `docs/studies/260817_loss.md`, which reads the aux share "from Aim") can
  only be opened with `aim` installed outside the project environment
  (e.g. `uvx aim up --repo logs`). `.aim` stays in `.gitignore` for that reason.

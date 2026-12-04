# AGENTS.md

This file provides guidance to coding agents when working with code in this repository.

## Project

`muonly` trains a per-tracker-track binary classifier that preselects inner tracker tracks before the expensive track-to-muon-system extrapolation in CMS Phase-2 `MuonIdProducer`. Target is the post-arbitration `TrackerMuon` bit (`track_is_trk_muon`). The primary figure of merit is **TNR at TPR >= 99.9%** (`tnr_at_tpr_0p9999` in code tracks the stricter 99.99% point) — not AUROC, not loss.

## Commands

Dependencies are managed with `uv` (Python >= 3.12). Run everything through `uv run`; no venv activation.

```bash
uv sync                                          # install
uv run ruff check .                              # lint
uv run ruff format .                             # format

uv run python scripts/train.py mode=sanity-check # 2 epochs / 1024 events; run this before any real run
uv run python scripts/train.py exp=my-study run=baseline optim.max_epochs=100

uv run python scripts/select-model.py logs/<exp> -r    # best run by TNR@TPR>=99.99%, dir to stdout
uv run python scripts/predict.py -c logs/<exp>/<run>/checkpoints/best.pt -s test
uv run python scripts/export.py -c logs/<exp>/<run>/checkpoints/best.pt
uv run python scripts/benchmark-onnx.py ...      # per-event ONNX latency at batch size 1
```

There is no test suite. `mode=sanity-check` is the smoke test.

Batch submission uses `pueue` from fish scripts in `submit/` (see `submit/model-hpo-lca.fish` for the HPO grid pattern).

## Configuration (Hydra)

`scripts/train.py` uses `config_name="phase2-no-hit"`. `configs/phase2-no-hit.yaml` extends `configs/phase2.yaml` and disables RPC/GEM hits. Groups: `model`, `data`, `data_load`, `optim`, `loss`, `paths`, `torch`, `hydra`, `misc`, and optional `mode`.

Two override styles: group swaps (`model=vanilla_transformer`, `loss=bce`, `paths=uos`, `mode=dev`) and dotted keys (`model.model_dim=128`, `optim.lr=1e-4`, `torch.seed=1337`).

Non-obvious config mechanics:

- **Disabling an object type takes two edits.** `data.<obj>: null` drops it from the dataset and from `configure_model_in_keys`; `model.<obj>_dim: null` drops the embedder. `configs/phase2-no-hit.yaml` does both — mirror that pattern.
- **Custom resolvers (`${slug:2}`, `${randbits:}`, `${len:...}`) are registered inside `scripts/train.py`.** They do not exist elsewhere. `predict.py`/`export.py` therefore load the run's already-resolved `logs/<exp>/<run>/config.yaml` (saved with `resolve=True`) rather than recomposing from `configs/`. Any consumer of a run must do the same.
- **Data files are located as `<paths.data_root>/<data.label>/{train,val,test}.h5`.** `paths` presets set `data_root` per machine (`khu` default, `uos`); the `data` config sets `label` (the dataset directory name, e.g. `sim-phase2-d110-v001`). Override with `paths.data_root=/my/root` or `data.label=<dir>`. Runs made before this change store `paths.{train,val,test}_file` instead; to use them with `predict.py`, append `paths.data_root=<root> data.label=<dir>` as dotlist overrides.
- `PROJECT_ROOT` (used by `paths.root_dir`) is set from `scripts/train.py` itself, so training must be launched via that script.
- Unrecognized extra CLI args to `predict.py`/`export.py` are parsed as OmegaConf dotlist overrides merged onto the run config.

## Architecture

Pipeline: HDF5 → `TrackerTrackSelectionDataset` → preprocessing transforms (in-place via `apply_`) → `collate` (pad + boolean `*_data_mask`) → `TensorDictModule` → per-track logits.

- **TensorDict everywhere.** The model is wrapped in `TensorDictModule` with `in_keys` computed at runtime by `configure_model_in_keys(config)` and `out_keys=["logits"]`. Batches flow through as `TensorDict`, so adding a model input means adding it to the dataset, the data config, `configure_model_in_keys`, and the model signature.
- **Masking is the caller's job.** Models do not zero padded positions. Loss and metrics index with `batch["tracker_track_data_mask"]` before doing anything. Preserve that when touching `compute_loss`/`validate`/`evaluate` in `scripts/train.py`.
- **Models** (`src/muonly/nn/models/`) all take the same per-object `*_dim` args and emit one logit per track. `LatentCrossAttentionModel` (default) compresses ~88 muon-detector measurements into `muon_det_latent_len` Perceiver latents, then cross-attends each of ~7000 tracks to that latent memory with **no track self-attention** — cost stays linear in track count. `LatentAttentionModel`, `CrossAttentionModel`, `VanillaTransformerModel` are the alternatives. Building blocks live in `src/muonly/nn/transformers/`.
- **Loss framework** (`configs/loss/*.yaml`, `src/muonly/nn/losses.py`): each config has `pos_weight` (`auto` = train-set neg/pos ratio, or a number), a `criterion` that **must** use `reduction: none` (train/val average it themselves), and an optional `aux` list of batch-level terms. Each aux term needs `.name` and `.weight`; `compute_loss` logs it as `loss_<name>` and adds `weight * value` to the total. Rationale — mean BCE under-weights the hard-positive tail that sets the metric — is in `docs/loss.md`.
- **Preprocessing is duplicated.** `muonly.data.transforms` (referenced by `configs/data/*.yaml` `_target_`s) and `muonly.nn.processings` define the same `MinMaxScaling`/`SignedLog1p`/`Normalize`. Only the `data.transforms` versions are wired up; `nn.processings` is currently dead code re-exported through `muonly.nn`. Edit the `data.transforms` copy.
- **ONNX export bakes preprocessing in.** `Phase2NoHitModelWrapper` (`src/muonly/utils/onnx.py`) wraps model + per-object preprocessing so the graph takes **raw** features. `scripts/export.py` rebuilds preprocessing as `nn.Sequential`, not `Compose` — `Compose` is a plain class, so its buffers would not export as graph constants. Batch size in dummy inputs must be >= 2 (torch.export 0/1-specializes size-1 dims) and masks must be all-True (a fully-masked object type softmaxes over an empty set → NaN).
- **Checkpoints** are plain dicts: `{metric_name, model, optimizer, lr_scheduler, global_state}` state dicts, written by `muonly.callbacks.ModelCheckpoint`. `best.pt` is selected on **validation loss**, not on the primary TNR metric.
- The training loop runs `epoch=0` as validation-only (untrained baseline), so it iterates `max_epochs + 1` times.

## Run outputs

`logs/<exp>/<run>/` (gitignored):

| Path | Content |
| --- | --- |
| `config.yaml` | Fully resolved config; the reproducibility record |
| `checkpoints/best.pt` | Best-on-val-loss checkpoint |
| `results/best/val/val.json` | Final metrics of the best checkpoint (AUROC etc.) |
| `results/best/val/sas.json` | TNR + threshold at TPR = 0.99 / 0.999 / 0.9999 / 0.99999 |
| `results/best/val/*.png,*.pdf` | ROC, efficiency and rejection vs track pT |
| `learning-curves/learning-curve.csv`, `<key>.png` | Per-epoch train loss components and val metrics (rewritten every epoch) |
| `learning-curves/learning-rate.csv`, `learning-rate.png` | Per-step learning rate |
| `model-summary.txt`, `hydra.log`, `memory.csv`, `cuda-memory.csv` | Diagnostics |

Set `exp` and `run` explicitly for readable run dirs; `run` otherwise defaults to timestamp + random slug.

## Known issue

`torch.sdpa_backend` defaults to `math`, not the optimized kernel. The optimized bfloat16 SDPA CUDA path corrupts validation targets (invalid `16777216` = 2^24) on the RTX 5090. See `docs/issues/260613_target-16777216.md`. `sdpa_kernel_context` only accepts `default` or `math`.

Aim was removed. `LearningCurveLogger` and `LearningRateLogger` (`src/muonly/callbacks/learning_curve.py`) write per-epoch metrics and the per-step learning rate to `learning-curves/`; there is no per-step training loss and no run-comparison UI. The train `loss` includes the weighted aux terms but the val `loss` does not, so with an aux loss compare val `loss` with train `loss_base`. See `docs/issues/resolved/261203_no-metric-tracking.md`.

## Documentation

Read these when the task touches their area:

- `docs/getting-started.md` — onboarding, first run, run outputs, reading order.
- `docs/overview.md` — project goal, proposed reconstruction flow, current status.
- `docs/metric.md` — TNR at TPR >= 99.9%, its `BinarySpecificityAtSensitivity` computation, evaluation procedure.
- `docs/loss.md` — config-driven loss framework and auxiliary terms.
- `docs/onnx.md` — ONNX export, wrapper, input/output contract.
- `docs/data/data-format.md` — input/output tensor shapes, dtypes, feature order, masks, preprocessing.
- `docs/data/data.md` — Phase-2 SingleMu sample and multiplicity statistics.
- `docs/data/muon-id-producer.md` — existing tracker muon reconstruction and label definition.
- `docs/data/ntuplizer.md` — DeepMuonReco ntuple production and ROOT→HDF5 conversion.
- `docs/studies/260817_loss.md` — loss ablation study: run matrix, commands, results.
- `docs/studies/260817_model-hpo-lca.md` — `LatentCrossAttentionModel` capacity HPO and selected config.
- `docs/dev/plan.md` — prioritized plan for improving TNR@TPR>=99.9%.
- `docs/issues/260613_target-16777216.md` — the SDPA/bfloat16 target-corruption issue.
- `docs/issues/resolved/261203_no-metric-tracking.md` — (resolved) what was lost when Aim was removed, what the learning-curve CSVs restore, and what is still missing.

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`muonly` trains a per-tracker-track binary classifier that preselects inner tracker tracks before the expensive track-to-muon-system extrapolation in CMS `MuonIdProducer`. The target is the post-arbitration `TrackerMuon` bit (`track_is_trk_muon`). The figure of merit is **TNR at a very high TPR**, not AUROC or loss: the docs state TPR >= 99.9%, while the code logs `tnr_at_tpr_0p9999` (TPR >= 99.99%). See `docs/metric.md`.

## Commands

Dependencies are managed with `uv` (Python >= 3.12). Run everything through `uv run`; there is no venv to activate.

```bash
uv sync
uv run ruff check .          # lint (no other checks are configured)
uv run ruff format .

# Smoke test: 2 epochs on 1024 events. Run it before any real run. There is no test suite.
uv run python scripts/train.py mode=sanity-check

uv run python scripts/train.py exp=my-study run=baseline optim.max_epochs=100
uv run python scripts/train.py --config-name run3-mc mode=sanity-check   # Run 3 instead of Phase-2

uv run python scripts/select-model.py logs/<exp> -r          # rank the runs of an experiment
uv run python scripts/predict.py -c logs/<exp>/<run>/checkpoints/best.pt -i test   # -i: split name or .h5 path
uv run python scripts/export.py  -c logs/<exp>/<run>/checkpoints/best.pt           # -> <run_dir>/model.onnx
uv run python scripts/predict-onnx.py -m <model.onnx> -s test
uv run python scripts/benchmark-onnx.py -m <model.onnx> -s test   # per-event ONNX latency
uv run python scripts/get-prep-params.py <dataset>/train.h5       # MinMax ranges for configs/dataset/*.yaml
```

Batch jobs are queued with `pueue` from fish scripts in `submit/` (`submit/model-hpo-lca.fish` shows the HPO grid pattern). Training assumes CUDA (`torch.device: cuda:0`).

## Configuration (Hydra)

`scripts/train.py` uses `config_name="phase2-mc"`. Choose another top-level config with `--config-name`: `run3-mc` or `run3-data`. Each top-level config extends `configs/base.yaml` and picks a `dataset`. Config groups: `model`, `dataset`, `data_load`, `optim`, `loss`, `paths`, `torch`, `hydra`, `misc`, plus the optional `mode` (`debug`, `dev`, `sanity-check`) and `study` (`no-hit`). Override with group swaps (`model=vanilla_transformer`, `loss=bce`, `paths=uos`) or dotted keys (`model.model_dim=128`, `optim.lr=1e-4`, `torch.seed=1337`).

Config mechanics that are easy to miss:

- **Data path:** `<paths.data_root>/<dataset.name>/{train,val,test}.h5`. The `paths` presets (`khu` is the default, `uos`) set `data_root` for each machine. `dataset/*.yaml` sets `name`, the feature lists, the target, and the preprocessing transforms with their hard-coded MinMax ranges.
- **Disabling an object type takes two edits.** Set `dataset.<obj>: null` to drop it from the dataset and from `configure_model_in_keys`, and set `model.<obj>_dim: null` to drop its embedder. `configs/study/no-hit.yaml` and the Run 3 configs (no GEM segments) show the pattern. Tracker tracks, DT segments and CSC segments are required.
- **Custom resolvers** (`${slug:2}`, `${randbits:}`, `${len:...}`) are registered only in `scripts/train.py`, and `PROJECT_ROOT` (used by `paths.root_dir`) is also set there. As a result, `predict.py`, `export.py` and the other consumers of a run load the run's resolved `logs/<exp>/<run>/config.yaml` and never recompose from `configs/`. Unrecognized extra CLI arguments to those scripts are merged onto that config as OmegaConf dotlist overrides.
- `configs/preprocessing/default.yaml` is not part of the defaults list. Preprocessing is built from `dataset.<obj>.preprocessing`.

## Architecture

Pipeline: HDF5 → `TrackerTrackSelectionDataset` (loads everything into memory) → preprocessing applied in place with `apply_` → `collate` (pads and builds boolean `<obj>_data_mask`) → `TensorDictModule` → one logit per track.

- **TensorDict throughout.** The model is wrapped in `TensorDictModule`, with `in_keys` computed from the dataset config by `configure_model_in_keys` (`src/muonly/data/utils.py`) and `out_keys=["logits"]`. A new model input has to be added to the dataset class, the dataset config, `configure_model_in_keys` and the model signature.
- **Masking is the caller's job.** Models do not zero out padded positions. Loss and metrics index with `batch["tracker_track_data_mask"]` first; keep that behaviour in `compute_loss`, `validate` and `evaluate` in `scripts/train.py`.
- **Models** (`src/muonly/nn/models/`) take the same per-object `*_dim` arguments and return one logit per track. The default, `LatentCrossAttentionModel`, compresses the muon-detector measurements (about 88 per event) into `muon_det_latent_len` Perceiver latents. Each track (about 7000 per event) then cross-attends to those latents, with **no track self-attention**, so cost grows linearly with the number of tracks. The building blocks are in `src/muonly/nn/transformers/`.
- **Loss framework** (`configs/loss/*.yaml`, `src/muonly/nn/losses.py`): a loss config has three parts:
  - `pos_weight`: `auto` (the negative/positive ratio of the training set) or a number.
  - `criterion`: **must** use `reduction: none`, because the loop takes the mean itself.
  - `aux` (optional): a list of batch-level terms, each with `.name` and `.weight`.

  The train `loss` includes the weighted aux terms, but the val `loss` is the base criterion alone. With aux terms, compare the val `loss` with the train `loss_base`. The reasons for this design are in `docs/loss.md`.
- **Preprocessing has two copies.** `muonly.data.transforms` (the `_target_`s in `configs/dataset/*.yaml`) is the one in use. The `muonly.nn.processings` copy is dead code that is re-exported through `muonly.nn`, so edit `data.transforms`.
- **ONNX export bakes preprocessing into the graph.** `Phase2NoHitModelWrapper` (`src/muonly/utils/onnx.py`) wraps the model and preprocessing so that the graph takes **raw** features. Export has three constraints:
  - It handles only the Phase-2 no-hit input layout (tracks plus DT, CSC and GEM segments; see `INPUT_NAMES` in `scripts/export.py`).
  - `export.py` builds preprocessing as `nn.Sequential`, not `Compose`. `Compose` is a plain class, so its buffers would not be exported.
  - Dummy inputs need batch size >= 2 and masks that are all True.
- **Training loop:** epoch 0 is validation only (an untrained baseline), so the loop runs `max_epochs + 1` times. `checkpoints/best.pt` is chosen on **validation loss**, not on the TNR metric. A checkpoint is a plain dict of state dicts: `model`, `optimizer`, `lr_scheduler`, `global_state`.
- Run outputs go to `logs/<exp>/<run>/`, which `.gitignore` excludes (jj honours it too). That directory holds:
  - `config.yaml`
  - `checkpoints/`
  - `results/best/val/` (`val.json`, `sas.json` with TNR and threshold at several TPRs, ROC and efficiency plots)
  - `learning-curves/` (CSV and PNG files rewritten every epoch; there is no experiment tracker)
  - `predictions/`
  - memory traces

  `run` defaults to a timestamp followed by a random slug, so set `exp` and `run` explicitly.

## Known issue

`torch.sdpa_backend` defaults to `math` (the only other value it accepts is `default`). The optimized bfloat16 SDPA CUDA path corrupts validation targets (`16777216` = 2^24) on the RTX 5090. See `docs/issues/260613_target-16777216.md`.

## Version control (jj)

The repository is a colocated [Jujutsu](https://jj-vcs.github.io/jj/) (`jj`) repo: `.jj/` sits next to `.git/`. Use `jj` for all version-control operations, not `git`. Git stays in detached `HEAD`, which is expected; do not run `git checkout`, `git commit`, `git switch` or `git rebase`, because they fight jj's view of the working copy.

- **The working copy is a change.** `@` is snapshotted automatically on every `jj` command, so there is no staging area and no `git add`.
- **Commit:** `jj commit -m "<message>"` describes `@` and starts a new empty change on top of it. `jj describe -m "<message>"` only sets the message of `@`. To commit some files only, use `jj commit <paths> -m "<message>"`; `jj split` is interactive and not usable here.
- **Inspect:** `jj st`, `jj diff` (`--git` for a patch), `jj log`, `jj show <rev>`. Pass `--no-pager` when the output is captured.
- **Remotes:** `origin` is the personal fork, `upstream` is `cms-kr/DeepMuonReco`. Use `jj git fetch` and `jj git push`. Bookmarks (jj's branches) do not move on commit: run `jj bookmark set <name> -r <rev>` (for example `-r @-` after `jj commit`) before pushing.
- **Undo:** `jj undo` reverts the last operation, and `jj op log` lists earlier ones.
- Commit or push only when asked.

## Repository conventions

- Commit messages use Conventional Commits (`feat:`, `fix:`, `refactor:`, `chore:`, `docs:`).
- Docs for issues and studies are prefixed with their creation date as `YYMMDD_` (`docs/issues/`, `docs/studies/`). Resolved issues move to `docs/issues/resolved/`.
- `studies/NNN_<name>/` holds standalone analysis scripts with their own YAML inputs; they are not part of the package.

## Documentation

Read these when a task touches their area:

| Area | Docs |
| --- | --- |
| Goal, reconstruction flow, status | `docs/overview.md` |
| Metric and evaluation procedure | `docs/metric.md` |
| Losses | `docs/loss.md` |
| ONNX contract | `docs/onnx.md` |
| Tensor shapes and feature order | `docs/data/data-format.md` |
| Samples | `docs/data/data.md` |
| Label definition | `docs/data/muon-id-producer.md` |
| Ntuples and ROOT→HDF5 | `docs/data/ntuplizer.md` |
| Improvement plan | `docs/dev/plan.md` |
| Past studies | `docs/studies/` |

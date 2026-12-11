# Getting Started

This guide takes a new contributor from a fresh checkout to a first training
run, and then points to the reference documentation. It describes the tooling
only; the physics motivation is given in [Overview](overview.md).

## What the project does

The project trains a per-track binary classifier that preselects inner tracker
tracks before the expensive track-to-muon-system extrapolation in
`MuonIdProducer`. A track is positive if the corresponding post-arbitration
muon has its `TrackerMuon` bit set. The primary figure of merit is the true
negative rate at a true positive rate of at least 99.9%
(`tnr_at_tpr_0p9999`); see [Primary Evaluation Metric](metric.md).

## Environment

Dependencies are managed with [uv](https://docs.astral.sh/uv/); Python 3.12 or
newer is required.

```bash
uv sync
```

Run every command through `uv run`, which resolves the project environment
without a separate activation step. Training assumes a CUDA device
(`torch.device: cuda:0` in `configs/torch/default.yaml`).

## Data

Training uses three HDF5 splits (`train.h5`, `val.h5`, `test.h5`) produced from
DeepMuonReco ntuples. They are read from `<paths.data_root>/<data.label>/`:
the `paths` preset sets the root directory per machine, and the `data` config
sets `label`, the dataset directory name (`sim-phase2-d110-v001` for
`data=mu2030pu`).

| Preset | `data_root` |
| --- | --- |
| `khu` (default) | `/users/hep/joshin/store/deepmuonreco/dataset/` |
| `uos` | `/home/joshin/workspace-gate/DeepMuonReco/DeepMuonReco/data/` |

Select another preset with `paths=uos`, or point elsewhere with
`paths.data_root=/my/root` and `data.label=<dir>`. See [Dataset](data/data.md) for sample contents and
[Data Format](data/data-format.md) for tensor shapes and preprocessing.

## First run: sanity check

```bash
uv run python scripts/train.py mode=sanity-check
```

This trains for 2 epochs on 1024 training and 1024 validation events with batch
size 256, exercising the full pipeline in a few minutes. It must finish without
error before any full run is started.

## Full training run

```bash
uv run python scripts/train.py exp=my-study run=baseline optim.max_epochs=100
```

Configuration is composed by [Hydra](https://hydra.cc/) from `configs/`.
`scripts/train.py` loads `configs/phase2-no-hit.yaml`, which extends
`configs/phase2.yaml` and disables the RPC and GEM hit inputs. Defaults are
`model=latent_cross_attention`, `data=mu2030pu`, `loss=focal`, `paths=khu`.

Two override styles are available:

- **Config groups**, which swap a whole file:
  `model=vanilla_transformer`, `loss=bce`, `paths=uos`, `mode=dev`.
- **Dotted keys**, which override single values:
  `model.model_dim=128`, `optim.lr=1e-4`, `data_load.batch_size=256`,
  `torch.seed=20260710`.

Set `exp` and `run` explicitly to obtain a readable run directory; otherwise
`run` defaults to a timestamp plus a random slug.

## Run outputs

Each run writes to `logs/<exp>/<run>/`. This directory is not tracked by git.

| Path | Content |
| --- | --- |
| `config.yaml` | Fully resolved configuration; the reproducibility record of the run. |
| `checkpoints/best.pt` | Best checkpoint, selected on validation loss. |
| `results/best/val.json` | Final validation metrics of the best checkpoint (AUROC and others). |
| `results/best/sas.json` | TNR and score threshold at TPR = 0.99, 0.999, 0.9999, 0.99999. |
| `results/best/*.png`, `*.pdf` | ROC curve, and efficiency and rejection versus track `pT`. |
| `model-summary.txt` | Layer summary and parameter counts. |
| `hydra.log` | Job log. |
| `memory.csv`, `cuda-memory.csv` | Host and device memory traces. |
| `learning-curves/learning-curve.csv`, `<key>.png` | Per-epoch train loss components and validation metrics, one plot per metric. |
| `learning-curves/learning-rate.csv`, `learning-rate.png` | Learning rate of every step. |

## Monitoring

There is no experiment tracker. After every epoch, `learning-curves/` is
rewritten: `learning-curve.csv` has one row per epoch with the `train_<key>`
and `val_<key>` columns, and there is one `<key>.png` per metric. Epoch 0 only
validates, so its train columns are empty. The learning rate of every step is in
`learning-rate.csv` and `learning-rate.png`. The final metrics of the best
checkpoint go to `results/best/val/val.json` and `sas.json`. The validation
quantity to watch is `tnr_at_tpr_0p9999`.

The train `loss` is the total loss, including the weighted auxiliary terms; the
validation `loss` is the base criterion only. With an auxiliary loss, compare the
validation `loss` with the train `loss_base`. See
[No metric tracking](issues/resolved/261203_no-metric-tracking.md) for what is still missing.

## After training

```bash
# per-track scores written to HDF5
uv run python scripts/predict.py -c logs/<exp>/<run>/checkpoints/best.pt -i <data>/test.h5 -o logs/<exp>/<run>/predictions/test.h5

# ONNX export with preprocessing baked into the graph
uv run python scripts/export.py -c logs/<exp>/<run>/checkpoints/best.pt
```

Export details are documented in [ONNX Export](onnx.md).

## Known issue

`torch.sdpa_backend` defaults to `math` rather than the optimized kernel. The
optimized bfloat16 SDPA CUDA path corrupts validation targets on the RTX 5090;
see [Invalid target value 16777216](issues/260613_target-16777216.md).

## Where to read next

| Document | Purpose |
| --- | --- |
| [overview.md](overview.md) | Project goal, proposed reconstruction flow, current status. |
| [metric.md](metric.md) | Definition and computation of TNR at TPR >= 99.9%. |
| [data/data-format.md](data/data-format.md) | Model input and output tensors, feature order, masks, preprocessing. |
| [data/data.md](data/data.md) | Training sample and object multiplicity statistics. |
| [loss.md](loss.md) | Config-driven loss framework and auxiliary terms. |
| [studies/260817_loss.md](studies/260817_loss.md) | Loss ablation study and its conclusions. |
| [dev/plan.md](dev/plan.md) | Prioritized plan for improving model performance. |
| [data/muon-id-producer.md](data/muon-id-producer.md) | Existing tracker muon reconstruction and label definition. |
| [data/ntuplizer.md](data/ntuplizer.md) | Ntuple production and ROOT-to-HDF5 conversion. |
| [onnx.md](onnx.md) | ONNX export for downstream CMSSW inference. |

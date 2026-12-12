# Data–MC Discrepancy of the Run 3 Models

Status: **both Run 3 models compared**.

- The model trained on simulation misses its TPR target on data by a factor of
  about 5. Muon-system occupancy accounts for part of the gap, and the cause is
  not yet isolated.
- The model trained on data keeps its TPR target on simulation, at a TNR at
  least as high as the simulation-trained model's own. The exception is the
  0.45% of simulated events with no GEM hits. Every data event has GEM hits,
  and in those events the data-trained model rejects three quarters of the
  TrackerMuons at the 99.9% threshold.

## Question

How does each Run 3 model respond to the sample it was not trained on? In
particular, does a score threshold frozen on the training domain keep its TPR
and TNR on the other sample, as `docs/metric.md` assumes when it freezes a
threshold before the final evaluation? Is the gap symmetric between the two
directions?

## Setup

| | Simulation | Data |
| --- | --- | --- |
| Dataset (validation split) | `sim-run3-singlemu-v001` | `data-run3-muon0-2024cde-v001` |
| Events | 49,000 | 49,000 |
| Good tracker tracks (scored) | 13,072,310 | 14,646,399 |
| TrackerMuons (prevalence) | 250,101 (1.91%) | 379,769 (2.59%) |
| Global muons among TrackerMuons | 37.0% | 20.0% |
| Events without GEM hits | 221 (0.45%) | 2 (0.004%) |

| | Trained on simulation | Trained on data |
| --- | --- | --- |
| Run | `logs/run3-mc/max-epochs-100` | `logs/run3-data/max-epochs-100` |
| Training set | `sim-run3-singlemu-v001` | `data-run3-muon0-2024cde-v001` |
| Reference sample | Simulation | Data |

Both models use the best checkpoint of a `LatentCrossAttentionModel` (`D=128`,
`Z=64`). Their run configs are identical apart from the dataset and the seed,
including the preprocessing ranges. They read tracker tracks, DT and CSC
segments, and RPC and GEM hits (no GEM segments). The scores are the output of
`scripts/predict.py`.

The label `track_is_trk_muon` is a reconstruction output, so data has it too,
and TPR and TNR are measured the same way on both samples.

For each model, the score thresholds are frozen on its training domain, the
reference sample. Each is the highest threshold with `TPR >= target` on the
reference, a track passes when `score >= threshold`, and the threshold is
applied unchanged to the other sample. To separate a shift of the scores from a
loss of separation, the study also freezes the other sample's own threshold for
each target ("recalibrated").

### Sources and reproduction

```bash
cd studies/001_data-mc-discrepancy-run3
uv run python compare.py -c configs/run3-mc-model.yaml -o outputs/run3-mc-model
uv run python compare.py -c configs/run3-data-model.yaml -o outputs/run3-data-model
```

Each config names the model and lists the prediction and input file of each
sample, and marks the reference sample. Both configs list simulation first, so
simulation is blue and data orange in every figure. The script runs on the CPU
in about a minute per config. It writes:

- `summary.md` and `summary.json`: every number quoted below. Operating points
  are given for all events, for low-occupancy events, and for events with GEM
  hits.
- `score.png`: score distributions.
- `roc.png`: TNR against `1 - TPR`, with the frozen operating points marked.
- `tpr0p999/*.png` and `tpr0p9999/*.png`: inefficiency, TNR and track
  population against track pT, η and φ, and against the per-event number of
  good tracks, DT and CSC segments, and RPC and GEM hits. The first GEM bin
  holds the events without GEM hits.

`.gitignore` excludes `*.png`, so regenerate the figures with the commands
above.

The predictions of the data-trained model were made for this study:

```bash
R=logs/run3-data/max-epochs-100
uv run python scripts/predict.py -c $R/checkpoints/best.pt -i val
uv run python scripts/predict.py -c $R/checkpoints/best.pt \
    -i /users/hep/joshin/store/deepmuonreco/dataset/sim-run3-singlemu-v001/val.h5 \
    -o $R/predictions/best/sim-run3_val.h5
```

Its scores on data are identical to the older `$R/predictions/val.h5`.

## Results: model trained on simulation

### Operating points

With the threshold frozen on simulation:

| Target TPR | Threshold | TPR, simulation | TPR, data | Inefficiency, data / simulation | TNR, simulation | TNR, data | Sent to extrapolation, simulation | Sent to extrapolation, data |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 99% | 0.4922 | 99.018% | 97.095% | 3.0 | 92.81% | 87.91% | 8.95% | 14.29% |
| 99.9% | 0.2988 | 99.900% (250 lost) | 99.444% (2,113 lost) | 5.6 | 87.31% | 79.71% | 14.36% | 22.35% |
| 99.99% | 0.1099 | 99.990% (25 lost) | 99.949% (195 lost) | 5.1 | 75.36% | 63.74% | 26.09% | 37.91% |

On data, the frozen threshold loses 3 to 6 times as many TrackerMuons as it
does on simulation. It also sends 1.5 to 1.6 times as many tracks to
extrapolation.

With the threshold recalibrated on data:

| Target TPR | Data threshold | TNR, data | Sent to extrapolation, data |
| --- | ---: | ---: | ---: |
| 99% | 0.3652 | 82.74% | 19.38% |
| 99.9% | 0.1475 | 68.98% | 32.80% |
| 99.99% | 0.0645 | 50.76% | 50.55% |

Recalibration restores the TPR, but the model separates the classes less well
on data. At TPR 99.9%, TNR falls from 87.3% on simulation to 69.0% on data, and
the fraction of tracks sent to extrapolation rises from 14.4% to 32.8%. The
model trained on data reaches 81.1% on the same events (see below).

### Score distributions

`score.png` shows that the classes move towards each other on data. Data
TrackerMuons sit at lower scores, and data's other tracks have a heavier
high-score tail. Part of the difference in shape is a difference in population.
29% of simulated TrackerMuons score above 0.88, and 85% of those have pT above
20 GeV. On data only 2.6% score that high: 27% of simulated TrackerMuons have
pT above 20 GeV, against 9.1% on data.

### Kinematics

Data's inefficiency exceeds simulation's in every bin of pT, η and φ
(`outputs/run3-mc-model/tpr0p999/pt.png`, `eta.png`, `phi.png`), so a
different kinematic population does not explain the gap. At the 99.9%
threshold:

| Region | Inefficiency, simulation | Inefficiency, data | TNR, simulation | TNR, data |
| --- | ---: | ---: | ---: | ---: |
| `3 <= pT < 5` GeV | 0.44% | 1.80% | 86.1% | 76.8% |
| `5 <= pT < 10` GeV | 0.094% | 1.24% | 85.4% | 69.9% |
| `pT >= 20` GeV | 0.004% | 0.11% | 60.8% | 35.3% |
| `\|η\| < 0.9` | 0.053% | 1.12% | 94.8% | 85.8% |
| `1.2 <= \|η\| < 2.1` | 0.096% | 0.44% | 81.7% | 72.8% |

The loss is not limited to TrackerMuons made of coincidental track–segment
matches. Global muons are lost 25 times as often on data (0.377% against
0.015%), and tracker-only TrackerMuons 4 times as often (0.601% against
0.150%).

### Muon-system occupancy

Data events have far more hits and segments than the simulated events:

| Per-event mean | Simulation | Data |
| --- | ---: | ---: |
| DT segments | 4.4 | 6.7 |
| CSC segments | 11.4 | 15.7 |
| RPC hits | 8.8 | 26.1 |
| GEM hits | 11.7 | 78.9 |

The 99th percentile of simulated events is 20 RPC hits and 28 GEM hits. The
data medians are 25 RPC hits and 37 GEM hits, and 22.8% of data events have 80
or more GEM hits, which no simulated event reaches. Most data events therefore
lie outside the occupancy the model was trained on.

On data, the inefficiency at the 99.9% threshold rises steadily with the number
of GEM hits: from 0.19% at 10 to 15 hits to 2.6% at 400 or more
(`outputs/run3-mc-model/tpr0p999/n_gem_hit.png`). It also rises with the
number of RPC hits. Even at matched occupancy, data's inefficiency stays above
simulation's:

| Bin | Inefficiency, simulation | Inefficiency, data |
| --- | ---: | ---: |
| 10 to 19 GEM hits | 0.10% | 0.23% |
| 10 to 19 RPC hits | 0.087% | 0.43% |
| 10 to 19 CSC segments | 0.098% | 0.54% |
| 2 to 5 DT segments | 0.11% | 0.48% |

A low-occupancy event has fewer than 12 DT segments, 30 CSC segments, 20 RPC
hits and 30 GEM hits, all four at once. That covers 89.6% of simulated events
but only 6.5% of data events. In those events, data's inefficiency at the
99.9% threshold is 0.237% (48 of 20,222), against 0.094% for simulation, so the
ratio is 2.5 rather than 5.6. TNR is 81.2% against 87.6%. Occupancy therefore
accounts for part of the gap but does not close it. This is not a clean
decomposition, because the low-occupancy data events are a small subset that
may differ in other ways.

## Results: model trained on data

### Operating points

With the threshold frozen on data:

| Target TPR | Threshold | TPR, data | TPR, simulation | TPR, simulation with GEM hits | TNR, data | TNR, simulation | Sent to extrapolation, data | Sent to extrapolation, simulation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 99% | 0.4980 | 99.003% | 99.090% | 99.287% | 88.67% | 93.08% | 13.60% | 8.69% |
| 99.9% | 0.2480 | 99.901% (376 lost) | 99.779% (553 lost) | 99.947% (133 lost) | 81.09% | 88.17% | 21.01% | 13.51% |
| 99.99% | 0.0593 | 99.991% (36 lost) | 99.923% (192 lost) | 99.991% (23 lost) | 66.00% | 77.02% | 35.71% | 24.45% |

Over all simulated events, the threshold misses its target at 99.9% and 99.99%:
at 99.9% it loses 2.2 times as many TrackerMuons on simulation as on data.
Almost all of that loss comes from the 221 simulated events with no GEM hits.
In the other events the threshold keeps every target, and at 99.9% it loses
half as many TrackerMuons as on data. TNR on simulation is about the same with
or without those events (88.14% against 88.17% at 99.9%).

### Events without GEM hits

The 221 simulated events without GEM hits hold 556 TrackerMuons. At the 99.9%
threshold the data-trained model loses 420 of them (TPR 24.5%), which is 76% of
its 553 losses on simulation. At the 99% and 99.99% thresholds it loses 496 and
169. The cliff is at exactly zero hits: in simulated events with 1 to 4 GEM
hits the inefficiency is 0.065% (8 of 12,329), and with 5 or more it is
0.053% (`outputs/run3-data-model/tpr0p999/n_gem_hit.png`).

In those events the scores collapse. The median score is 0.082 for
TrackerMuons and 0.053 for the other tracks, against 0.906 for the same
TrackerMuons under the simulation-trained model. The lost tracks include real
muons: a one-off check with the simulation truth (`track_match_tp_idx`,
`tp_pdg_id`, not part of `compare.py`) finds 358 gun muons in these events, and
the model loses 63% of them at the 99.9% threshold. 98% of the lost ones lie
outside the GE1/1 acceptance (`1.55 < |η| < 2.18`), and half have `|η| < 1.2`.

The data-trained model never saw such an event. The minimum number of GEM hits
per event in its training set is 1 (`train-set-summary.json`). Only 2 of the
49,000 data validation events have no GEM hits, and neither has a good track,
so the failure cannot be measured on data.

### Separation

`score.png` shows that, under the data-trained model, the TrackerMuons of the
two samples have nearly the same score distribution. Simulation's only clear
difference is a small bump near a score of 0.05, from the events without GEM
hits. The ROC curves (`roc.png`) cross: above `1 - TPR` of about `1.5 × 10^-3` the
model separates simulated tracks better than data tracks, and below it the
events without GEM hits pull the simulation curve down.

## Comparison of the two models

TNR, each at the threshold recalibrated on the sample it is evaluated on:

| Target TPR | Evaluated on | Trained on simulation | Trained on data |
| --- | --- | ---: | ---: |
| 99% | Simulation, all events | 92.81% | 93.27% |
| 99% | Simulation, events with GEM hits | 92.79%* | 93.59% |
| 99% | Data | 82.74% | 88.67% |
| 99.9% | Simulation, all events | 87.31% | 78.81% |
| 99.9% | Simulation, events with GEM hits | 87.29%* | 89.48% |
| 99.9% | Data | 68.98% | 81.09% |
| 99.99% | Simulation, all events | 75.36% | 49.29% |
| 99.99% | Simulation, events with GEM hits | 75.32%* | 78.83% |
| 99.99% | Data | 50.76% | 66.00% |

\* At the threshold frozen on all simulated events. On the events with GEM
hits it gives TPR 99.020%, 99.901% and 99.991%, at or above each target.

On data, the data-trained model is ahead by 6 to 15 points. On simulated events
with GEM hits it is also ahead, by 0.8 to 3.5 points, although it never saw
simulation. Only the events without GEM hits put it behind on simulation. At
TPR 99.9% it sends 21.0% of data tracks to extrapolation, against 32.8% for the
simulation-trained model.

## Interpretation

Established:

1. A threshold frozen on simulation is not safe on data. At the 99.9% and
   99.99% targets, data loses about 5 times as many TrackerMuons as the target
   allows.
2. Beyond the threshold shift, the simulation-trained model separates the
   classes worse on data. At TPR 99.9%, TNR is 69.0% against 87.3%. The
   data-trained model reaches 81.1% on the same data, so most of the loss comes
   from the training domain, not from data being inseparable.
3. The degradation appears in every kinematic bin, for global and for
   tracker-only muons. It grows with RPC and GEM occupancy, and data's
   occupancy lies far outside the simulation training range.
4. The gap is not symmetric. A threshold frozen on data keeps its TPR on
   simulated events with GEM hits, and the data-trained model separates them at
   least as well as the simulation-trained model does. Data's inputs cover the
   simulated ones, apart from events without GEM hits, but simulation's do not
   cover data's.
5. The data-trained model fails on events without GEM hits, which lie outside
   its training range. It rejects real muons in them, including muons far from
   the GEM acceptance.

Not established:

- Whether occupancy causes the simulation-trained model's degradation. The
  evidence is a correlation, and the occupancies are correlated with one
  another and with event activity. Item 4 fits a coverage explanation, but
  does not single out occupancy.
- What causes the 2.5 times gap that remains at simulation-like occupancy.
  Candidates are mismodelled segment and hit features (positions, directions,
  alignment, noise) and the different composition of the TrackerMuons. 80% of
  data's TrackerMuons are tracker-only, against 63% in simulation.
- Why an empty GEM set breaks the data-trained model. The model concatenates
  all muon-detector measurements into one sequence for its latents
  (`src/muonly/nn/models/latent_cross_attention.py:186`), so no GEM hits means
  only fewer tokens. The collapse is learned, and a single GEM hit avoids it.
- Why the data-trained model beats the simulation-trained one on simulation.
  Candidates are the more varied training inputs and the larger number of
  TrackerMuons in data (7.75 per event against 5.1 in the validation sets).

## Caveats

- Each model's numbers on its reference sample are in-sample: the thresholds
  are frozen on the same validation events, and the best checkpoint was chosen
  on the validation loss of that split. The other sample is independent of
  both. Final numbers should use the test splits.
- Statistics are small at 99.99%. The simulation-trained model loses 25
  TrackerMuons on simulation and 195 on data, 2 of them in low-occupancy data
  events. The data-trained model loses 36 on data and 192 on simulation, 23 of
  them in events with GEM hits.
- `scripts/predict.py` runs under bfloat16 autocast and evaluates the sigmoid in
  bfloat16. The scores therefore sit on a grid with steps of 2^-9 in
  [0.25, 0.5) and 2^-8 in [0.5, 1), and every threshold is a grid value.
- `sas.json` picks the threshold whose TPR is nearest the target
  (`argmin |TPR - target|`, `scripts/train.py:383`), not the highest threshold
  with `TPR >= target` that `docs/metric.md` defines. Where the nearest TPR is
  below the target, its threshold is one grid step above this study's. That
  happens at 99% for the simulation-trained model (0.4941, TPR 98.991%) and at
  99.9% and 99.99% for the data-trained model (0.2490, TPR 99.899%; 0.0601,
  TPR 99.9897%). The other entries agree.
- The two samples differ in physics: a single-muon gun with pileup against
  collision data triggered by Muon0. Prevalence and the share of global muons
  differ as a result.

## Next steps

1. Make the data-trained model robust to missing GEM hits, for example by
   dropping every GEM hit from a fraction of training events, and repeat this
   comparison. Check whether real data has runs or lumisections without GEM
   readout, where the current model would reject real muons.
2. Train the Run 3 model without RPC and GEM hits (`study=no-hit`) and repeat
   this comparison. If the gap between data and simulation shrinks, the hits
   drive it.
3. Compare the per-object input features between data and simulation, by
   station: segment and hit positions and directions.
   `studies/000_data-plot` covers only multiplicities and track kinematics.
4. Find where data's GEM hits come from. Check the occupancy per chamber
   (`gem_hit_rawid`) for noisy or hot chambers.

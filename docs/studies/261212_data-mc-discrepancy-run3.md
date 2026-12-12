# Data–MC Discrepancy of the Run 3 Model

Status: **first comparison done**. A threshold frozen on simulation misses its
TPR target on data by a factor of about 5. Muon-system occupancy accounts for
part of the gap, and the cause is not yet isolated.

## Question

How does the Run 3 model, trained on simulation, respond to collision data?
In particular, does a score threshold frozen on simulation keep its TPR and TNR
on data, as `docs/metric.md` assumes when it freezes a threshold before the
final evaluation?

## Setup

| | Simulation | Data |
| --- | --- | --- |
| Dataset (validation split) | `sim-run3-singlemu-v001` | `data-run3-muon0-2024cde-v001` |
| Events | 49,000 | 49,000 |
| Good tracker tracks (scored) | 13,072,310 | 14,646,399 |
| TrackerMuons (prevalence) | 250,101 (1.91%) | 379,769 (2.59%) |
| Global muons among TrackerMuons | 37.0% | 20.0% |

The model is the best checkpoint of `logs/run3-mc/max-epochs-100`
(`LatentCrossAttentionModel`, `D=128`, `Z=64`). It reads tracker tracks, DT and
CSC segments, and RPC and GEM hits (no GEM segments). The scores are the output
of `scripts/predict.py`.

The label `track_is_trk_muon` is a reconstruction output, so data has it too,
and TPR and TNR are measured the same way on both samples.

Score thresholds are frozen on simulation, the reference sample. Each is the
highest threshold with `TPR >= target` on simulation, a track passes when
`score >= threshold`, and the threshold is applied unchanged to data. To
separate a shift of the scores from a loss of separation, the study also
freezes the data's own threshold for each target ("recalibrated").

### Sources and reproduction

```bash
cd studies/001_data-mc-discrepancy-run3
uv run python compare.py -c configs/run3.yaml -o outputs/run3
```

`configs/run3.yaml` lists the prediction and input file of each sample. The
script runs on the CPU in about a minute. It writes:

- `summary.md` and `summary.json`: every number quoted below.
- `score.png`: score distributions.
- `roc.png`: TNR against `1 - TPR`, with the frozen operating points marked.
- `tpr0p999/*.png` and `tpr0p9999/*.png`: inefficiency, TNR and track
  population against track pT, η and φ, and against the per-event number of
  good tracks, DT and CSC segments, and RPC and GEM hits.

`.gitignore` excludes `*.png`, so regenerate the figures with the command above.

## Results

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
the fraction of tracks sent to extrapolation rises from 14.4% to 32.8%. For
comparison, the model trained on data (`logs/run3-data/max-epochs-100`) reports
TNR 81.1% on the same data validation events in its `sas.json`. That value is
at TPR 99.899%, the nearest measured point to 99.9%; see the caveats.

### Score distributions

`score.png` shows that the classes move towards each other on data. Data
TrackerMuons sit at lower scores, and data's other tracks have a heavier
high-score tail. Part of the difference in shape is a difference in population.
29% of simulated TrackerMuons score above 0.88, and 85% of those have pT above
20 GeV. On data only 2.6% score that high: 27% of simulated TrackerMuons have
pT above 20 GeV, against 9.1% on data.

### Kinematics

Data's inefficiency exceeds simulation's in every bin of pT, η and φ
(`tpr0p999/pt.png`, `eta.png`, `phi.png`), so a different kinematic population
does not explain the gap. At the 99.9% threshold:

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
(`tpr0p999/n_gem_hit.png`). It also rises with the number of RPC hits. Even at
matched occupancy, data's inefficiency stays above simulation's:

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

## Interpretation

Established:

1. A threshold frozen on simulation is not safe on data. At the 99.9% and
   99.99% targets, data loses about 5 times as many TrackerMuons as the target
   allows.
2. Beyond the threshold shift, the model separates the classes worse on data.
   At TPR 99.9%, TNR is 69.0% against 87.3%.
3. The degradation appears in every kinematic bin, for global and for
   tracker-only muons. It grows with RPC and GEM occupancy, and data's
   occupancy lies far outside the training range.

Not established:

- Whether occupancy causes the degradation. The evidence is a correlation, and
  the occupancies are correlated with one another and with event activity.
- What causes the 2.5 times gap that remains at simulation-like occupancy.
  Candidates are mismodelled segment and hit features (positions, directions,
  alignment, noise) and the different composition of the TrackerMuons. 80% of
  data's TrackerMuons are tracker-only, against 63% in simulation.

## Caveats

- The simulation numbers are in-sample: the thresholds are frozen on the same
  simulated validation events, so simulation's TPR equals the target by
  construction. The data are independent of the thresholds. Final numbers
  should use the test splits.
- Statistics are small at 99.99%: 25 lost TrackerMuons in simulation and 195 in
  data. In the low-occupancy data events, 2 are lost.
- `scripts/predict.py` runs under bfloat16 autocast and evaluates the sigmoid in
  bfloat16. The scores therefore sit on a grid with steps of 2^-9 in
  [0.25, 0.5) and 2^-8 in [0.5, 1), and every threshold is a grid value.
- `sas.json` picks the threshold whose TPR is nearest the target
  (`argmin |TPR - target|`, `scripts/train.py:383`), not the highest threshold
  with `TPR >= target` that `docs/metric.md` defines. Its 99% entry
  (threshold 0.4941, TPR 98.991%) is one grid step above the threshold this
  study uses (0.4922, TPR 99.018%). The 99.9% and 99.99% entries agree.
- The two samples differ in physics: a single-muon gun with pileup against
  collision data triggered by Muon0. Prevalence and the share of global muons
  differ as a result.

## Next steps

1. Train the Run 3 model without RPC and GEM hits (`study=no-hit`) and repeat
   this comparison. If the data/simulation gap shrinks, the hits drive it.
2. Compare the per-object input features between data and simulation, by
   station: segment and hit positions and directions.
   `studies/000_data-plot` covers only multiplicities and track kinematics.
3. Find where data's GEM hits come from. Check the occupancy per chamber
   (`gem_hit_rawid`) for noisy or hot chambers.
4. Apply the data-trained model (`logs/run3-data/max-epochs-100`) to both
   samples with this script, to see whether training on data alone reverses the
   gap.

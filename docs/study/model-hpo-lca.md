# Latent Cross-Attention Model Hyperparameter Study

Status: **single-seed model selection complete** (`D=128`, `Z=64`,
`Lproc=1`, `Ldec=4` selected); seed robustness, inference benchmarking, and
test-set evaluation pending.

This study tunes the capacity of `LatentCrossAttentionModel`. The primary
selection metric is validation-set **TNR at TPR >= 99.99%**. This is a stricter
working point than the 99.9% project default defined in `docs/metric.md`. The
analysis uses the 30 runs collected in
`logs/model-hpo-lca/summary.csv`.

## Question

How do model width, latent count, processor depth, and decoder depth affect
background rejection at the required signal efficiency, and which tested
configuration should be carried forward?

The run-name notation is:

- `D`: model dimension (`model_dim`)
- `Z`: number of muon-detector latents (`muon_det_latent_len`)
- `Lproc`: number of latent processor layers
- `Ldec`: number of decoder layers applied to each tracker track

## Experimental setup

The study varies the following architecture parameters:

| Parameter | Values |
| --- | --- |
| Model dimension, `D` | 64, 128, 256 |
| Latent count, `Z` | 32, 64 |
| Processor layers, `Lproc` | 1, 2 |
| Decoder layers, `Ldec` | 1, 2, 4 |

The full Cartesian grid was run for `D=64` and `D=128`. For `D=256`, only
`Z=32` was run, so the study contains 30 rather than 36 configurations. In
particular, no conclusion can be drawn about `D=256, Z=64`.

All resolved run configurations agree on the following fixed conditions:

| Factor | Value |
| --- | --- |
| Epochs | 100 |
| Seed | 1337 |
| Loss | focal, gamma=3 |
| Positive weight | 100 |
| Batch size | 128 |
| Precision / SDPA backend | bfloat16 / math |
| Attention heads | 8 |
| Widening factor | 4 |
| Dropout | 0 |

Every reported value comes from the best checkpoint's `sas.json`. Because all
runs use one seed, differences smaller than run-to-run seed variation should
not be treated as established architecture effects.

### Sources and reproduction

`submit/model-hpo-lca.fish` is the source of truth for the submitted grid, and
each run's resolved `config.yaml` records the effective training setup. Metrics
come from `logs/model-hpo-lca/<run>/results/best/sas.json`; parameter counts and
CUDA allocation figures come from `model-summary.txt` and
`cuda-memory-summary.txt` in the same run directory.

Regenerate the CSV used for this analysis with:

```bash
uv run python scripts/collect-model-hpo-lca-result.py logs/model-hpo-lca
```

The collector requires all four working points from every matching run and
fails if a result is missing, rather than silently producing a partial table.

## Results

### Complete ranking

Configurations are ranked by the primary metric, TNR at TPR >= 99.99%. The
other working points are diagnostics and were not used to choose the winner.

| Rank | Configuration | TNR @ 99% | TNR @ 99.9% | **TNR @ 99.99%** | TNR @ 99.999% |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `D-128-Z-64-Lproc-1-Ldec-4` | 0.735936 | 0.613092 | **0.499235** | 0.367761 |
| 2 | `D-128-Z-64-Lproc-2-Ldec-2` | 0.733510 | 0.612064 | **0.492181** | 0.359418 |
| 3 | `D-128-Z-64-Lproc-2-Ldec-4` | 0.733514 | 0.611634 | **0.488995** | 0.313838 |
| 4 | `D-128-Z-64-Lproc-1-Ldec-2` | 0.726942 | 0.602129 | **0.486664** | 0.368046 |
| 5 | `D-256-Z-32-Lproc-2-Ldec-4` | 0.717133 | 0.590400 | **0.472774** | 0.350510 |
| 6 | `D-256-Z-32-Lproc-1-Ldec-2` | 0.717643 | 0.590064 | **0.467203** | 0.282419 |
| 7 | `D-256-Z-32-Lproc-1-Ldec-4` | 0.715725 | 0.588172 | **0.465088** | 0.362237 |
| 8 | `D-256-Z-32-Lproc-2-Ldec-2` | 0.703381 | 0.575680 | **0.458170** | 0.323677 |
| 9 | `D-64-Z-64-Lproc-2-Ldec-4` | 0.701467 | 0.571555 | **0.455503** | 0.359974 |
| 10 | `D-128-Z-32-Lproc-1-Ldec-4` | 0.699737 | 0.573355 | **0.453709** | 0.314487 |
| 11 | `D-64-Z-64-Lproc-1-Ldec-4` | 0.688222 | 0.559440 | **0.448657** | 0.349010 |
| 12 | `D-128-Z-32-Lproc-2-Ldec-2` | 0.688955 | 0.560862 | **0.443302** | 0.326874 |
| 13 | `D-128-Z-32-Lproc-1-Ldec-2` | 0.681150 | 0.552773 | **0.441987** | 0.336918 |
| 14 | `D-128-Z-32-Lproc-2-Ldec-4` | 0.685374 | 0.557414 | **0.441027** | 0.309972 |
| 15 | `D-64-Z-32-Lproc-1-Ldec-4` | 0.675127 | 0.546741 | **0.437245** | 0.334981 |
| 16 | `D-64-Z-32-Lproc-2-Ldec-4` | 0.671280 | 0.541229 | **0.433729** | 0.333288 |
| 17 | `D-64-Z-64-Lproc-2-Ldec-2` | 0.660033 | 0.526932 | **0.413441** | 0.312372 |
| 18 | `D-64-Z-64-Lproc-1-Ldec-2` | 0.653770 | 0.519590 | **0.409275** | 0.302326 |
| 19 | `D-64-Z-32-Lproc-2-Ldec-2` | 0.636104 | 0.502497 | **0.396094** | 0.312237 |
| 20 | `D-256-Z-32-Lproc-2-Ldec-1` | 0.651684 | 0.513531 | **0.387042** | 0.257015 |
| 21 | `D-64-Z-32-Lproc-1-Ldec-2` | 0.615823 | 0.485242 | **0.383491** | 0.283043 |
| 22 | `D-128-Z-64-Lproc-2-Ldec-1` | 0.631830 | 0.500931 | **0.380916** | 0.276875 |
| 23 | `D-128-Z-64-Lproc-1-Ldec-1` | 0.624042 | 0.492046 | **0.375919** | 0.271541 |
| 24 | `D-256-Z-32-Lproc-1-Ldec-1` | 0.628320 | 0.489103 | **0.366934** | 0.252259 |
| 25 | `D-128-Z-32-Lproc-1-Ldec-1` | 0.597296 | 0.466147 | **0.357513** | 0.266460 |
| 26 | `D-128-Z-32-Lproc-2-Ldec-1` | 0.588687 | 0.455541 | **0.341109** | 0.227376 |
| 27 | `D-64-Z-64-Lproc-1-Ldec-1` | 0.539031 | 0.409729 | **0.307673** | 0.219342 |
| 28 | `D-64-Z-64-Lproc-2-Ldec-1` | 0.514203 | 0.387086 | **0.283189** | 0.204540 |
| 29 | `D-64-Z-32-Lproc-2-Ldec-1` | 0.450980 | 0.325042 | **0.237500** | 0.175394 |
| 30 | `D-64-Z-32-Lproc-1-Ldec-1` | 0.458093 | 0.330134 | **0.235478** | 0.170001 |

The winning configuration also ranks first at TPR thresholds of 99%, 99.9%,
and 99.99%. At the most extreme diagnostic point, 99.999%, the shallower
`D-128-Z-64-Lproc-1-Ldec-2` is narrowly higher (0.368046 versus 0.367761).
This does not change the selection because the predefined target is 99.99%.

### Hyperparameter effects

The table below uses matched comparisons: for each change, all other available
hyperparameters are held fixed. This avoids relying on raw marginal means from
the incomplete grid.

| Change | Matched pairs | Mean change in TNR @ 99.99% | Improved pairs | Interpretation |
| --- | ---: | ---: | ---: | --- |
| `Ldec`: 1 -> 2 | 10 | **+0.111854** | 10/10 | Largest and most reliable effect |
| `D`: 64 -> 128 | 12 | **+0.063440** | 12/12 | Strong, consistent width benefit |
| `Z`: 32 -> 64 | 12 | **+0.036622** | 12/12 | Consistent benefit at `D=64/128` |
| `D`: 128 -> 256 | 6 | **+0.023094** | 6/6 | Benefit at `Z=32`, with diminishing return |
| `Ldec`: 2 -> 4 | 10 | **+0.020415** | 7/10 | Smaller and configuration-dependent benefit |
| `Lproc`: 1 -> 2 | 15 | **-0.000740** | 9/15 | No meaningful or consistent main effect |

The matched differences lead to the following conclusions:

1. **Decoder depth is the dominant lever.** Moving from one to two decoder
   layers improves every matched configuration by 0.071129--0.158594. A fourth
   layer still helps on average, but its gain is much smaller and is negative
   in three of ten comparisons.
2. **A 64-dimensional model is under-capacity.** Increasing `D` from 64 to 128
   improves all matched configurations. Increasing 128 to 256 also helps every
   `Z=32` comparison, but by less than half as much on average. The best
   `D=256, Z=32` result remains below the best `D=128, Z=64` result, indicating
   that width does not substitute fully for latent capacity.
3. **More latents consistently help in the tested range.** Increasing `Z` from
   32 to 64 improves all 12 available comparisons. This result is established
   only for `D=64/128`, because `D=256, Z=64` was not tested.
4. **A second processor layer is not justified by quality.** Its mean effect is
   nearly zero, the sign changes across configurations, and it hurts the
   winning four-decoder setup (0.499235 -> 0.488995).
5. **Capacity effects saturate and interact.** Mean TNR for decoder depths
   1/2/4 is 0.327327/0.439181/0.459596. At `D=128`, however, the average
   improvement from two to four decoder layers is only 0.004708, compared with
   0.043208 at `D=64`. The wider model obtains most of the decoder-depth benefit
   by two layers.

These are architecture effects under the fixed training recipe, not universal
effects. In particular, wider/deeper models were not given separate learning
rates or regularization settings.

## Selection

Select **`D-128-Z-64-Lproc-1-Ldec-4`**:

```yaml
model:
  model_dim: 128
  muon_det_latent_len: 64
  muon_det_num_processors: 1
  decoder_num_layers: 4
```

It has the highest primary score, 0.499235, and uses the shallower processor
favored by the matched processor-depth result. The selection is provisional
until repeated over matched seeds.

`D-128-Z-64-Lproc-2-Ldec-2` is the preferred efficiency alternative. It scores
0.492181, 0.007055 below the winner, while reducing parameter count from
1,203,201 to 1,004,417 (16.5%) and recorded peak training allocation from
8,518 MiB to 4,914 MiB (42.3%). These CUDA figures describe training memory,
not inference latency or deployment memory, so they are supporting information
rather than a production-efficiency measurement.

No final claim should be made that the four-decoder model is better than this
alternative from one seed: their primary-metric difference is 1.41% of
the winning score. If inference cost matters, the two configurations should be
treated as co-finalists until the robustness and latency studies are complete.

## TODO

- [ ] Repeat the winner and close alternatives with matched seeds. At minimum,
  include `D-128-Z-64-Lproc-{1,2}-Ldec-{2,4}` and report mean, standard
  deviation, and per-seed paired differences at TPR >= 99.99%.
- [ ] If further capacity scaling is planned, fill the missing `D=256, Z=64`
  cells, prioritizing `Lproc=1` and `Ldec={2,4}`. Retune the learning rate if
  the larger model is competitive.
- [ ] Benchmark batch-appropriate inference latency, peak inference memory, and
  downstream reconstruction timing for the quality winner and efficiency
  alternative.
- [ ] After architecture selection, freeze the validation-selected threshold
  and perform the independent test-set and differential evaluation prescribed
  by `docs/metric.md`.

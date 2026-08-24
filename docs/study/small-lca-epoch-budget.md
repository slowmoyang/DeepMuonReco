# Small Latent Cross-Attention Epoch-Budget Scan

## Summary

This report compares the 12 validation results in `logs/small-lca_E-*/*`.
The selection metric is TNR at the requested TPR of 99.99% (`tpr_requested =
0.9999`, record 2 in each `results/best/val/sas.json`). Each result is evaluated
from the checkpoint with the lowest validation loss, not from a checkpoint
selected directly on TNR.

The best configuration at every tested training budget is
`D64-H8-Lmu32-Lproc1-Ldec1-W4`. Its TNR increases from **0.234693** at 100
epochs to **0.383057** at 400 epochs and **0.390846** at 800 epochs. Extending
this configuration from 400 to 800 epochs adds only 0.007789 TNR, so most of
its observed improvement is obtained by 400 epochs.

All four configurations improve as the maximum epoch count increases, but the
mean improvement falls from +0.142873 for 100 -> 400 epochs to +0.052777 for
400 -> 800 epochs. The smaller or lower-capacity configurations benefit more
from the final 400 epochs than the two leading configurations.

## Experimental setup

The run names encode model dimension (`D`), attention heads (`H`),
muon-detector latent count (`Lmu`), processor layers (`Lproc`), decoder layers
(`Ldec`), and seed. The resolved configurations reveal one additional varying
parameter, widening factor (`W`), which is not encoded in the directory names.

| Configuration | `D` | `H` | `Lmu` | `Lproc` | `Ldec` | `W` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `D32-H4-Lmu32-Lproc1-Ldec1-W4` | 32 | 4 | 32 | 1 | 1 | 4 |
| `D64-H4-Lmu16-Lproc1-Ldec1-W4` | 64 | 4 | 16 | 1 | 1 | 4 |
| `D64-H4-Lmu32-Lproc1-Ldec1-W1` | 64 | 4 | 32 | 1 | 1 | 1 |
| `D64-H8-Lmu32-Lproc1-Ldec1-W4` | 64 | 8 | 32 | 1 | 1 | 4 |

The training recipe is otherwise fixed across the scan:

| Setting | Value |
| --- | --- |
| Maximum epochs | 100, 400, 800 |
| Seed | 1337 |
| Loss | Binary focal loss, gamma = 3 |
| Positive weight | 100 |
| Learning rate / weight decay | 0.0003 / 0.01 |
| Batch size | 128 |
| Precision / SDPA backend | bfloat16 / math |
| Dropout | 0 |

Changing `optim.max_epochs` also changes the total length of the warmup and
cosine-annealing schedule. The 100-, 400-, and 800-epoch runs are therefore
independent training schedules, not checkpoints from one continuously extended
run.

## Results by maximum epochs

| Configuration | 100 epochs | 400 epochs | 800 epochs | Delta 100 -> 400 | Delta 400 -> 800 | Delta 100 -> 800 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `D32-H4-Lmu32-Lproc1-Ldec1-W4` | 0.117725 | 0.250430 | 0.348798 | +0.132705 | +0.098368 | +0.231073 |
| `D64-H4-Lmu16-Lproc1-Ldec1-W4` | 0.212352 | 0.357129 | 0.379611 | +0.144777 | +0.022483 | +0.167259 |
| `D64-H4-Lmu32-Lproc1-Ldec1-W1` | 0.127608 | 0.273254 | 0.355721 | +0.145646 | +0.082468 | +0.228114 |
| **`D64-H8-Lmu32-Lproc1-Ldec1-W4`** | **0.234693** | **0.383057** | **0.390846** | **+0.148363** | **+0.007789** | **+0.156152** |
| **Mean** | **0.173094** | **0.315967** | **0.368744** | **+0.142873** | **+0.052777** | **+0.195650** |

The ranking is unchanged at all three budgets:

1. `D64-H8-Lmu32-Lproc1-Ldec1-W4`
2. `D64-H4-Lmu16-Lproc1-Ldec1-W4`
3. `D64-H4-Lmu32-Lproc1-Ldec1-W1`
4. `D32-H4-Lmu32-Lproc1-Ldec1-W4`

The leader exceeds the runner-up by 0.022342, 0.025928, and 0.011235 TNR at
100, 400, and 800 epochs, respectively. The smaller gap at 800 epochs means
that the final ordering is stable but not widely separated.

### Best-checkpoint epochs

The checkpoint used for each reported result was selected by minimum validation
loss. Those checkpoints occur near the end of every schedule:

| Configuration | 100-epoch run | 400-epoch run | 800-epoch run |
| --- | ---: | ---: | ---: |
| `D32-H4-Lmu32-Lproc1-Ldec1-W4` | 99 | 397 | 791 |
| `D64-H4-Lmu16-Lproc1-Ldec1-W4` | 98 | 400 | 797 |
| `D64-H4-Lmu32-Lproc1-Ldec1-W1` | 100 | 399 | 798 |
| `D64-H8-Lmu32-Lproc1-Ldec1-W4` | 99 | 393 | 784 |

The late checkpoints show that validation loss generally kept improving through
most of each schedule. This does not imply that the primary TNR metric improved
monotonically, because checkpoint selection is based on validation loss.

## Interpretation

### Effect of the epoch budget

- Going from 100 to 400 epochs improves every configuration by 0.132705 to
  0.148363. The mean TNR rises by 82.5% relative to the 100-epoch mean.
- Going from 400 to 800 epochs still improves every configuration, but the mean
  gain is only 0.052777, or 16.7% relative to the 400-epoch mean.
- The two leading configurations at 400 epochs show the clearest diminishing
  returns: the `D64-H8-Lmu32-W4` and `D64-H4-Lmu16-W4` runs gain only 0.007789
  and 0.022483, respectively. In contrast, `D32-H4-Lmu32-W4` and
  `D64-H4-Lmu32-W1` gain 0.098368 and 0.082468.
- Thus, 400 epochs capture most of the attainable quality for the leading
  configurations under these schedules, while 800 epochs remain useful for the
  weaker configurations.

### Architecture comparisons

The scan does not support clean one-parameter causal conclusions. It is not a
full factorial grid, and most apparent comparisons change more than one
hyperparameter:

- The `D64-H4-Lmu32` runs use `W=1`, whereas all other runs use `W=4`.
- Comparing `D64-H4-Lmu16-W4` with `D64-H4-Lmu32-W1` changes both latent count
  and widening factor.
- Comparing `D64-H4-Lmu32-W1` with `D64-H8-Lmu32-W4` changes both head count and
  widening factor.
- Comparing the `D32` and `D64` configurations with `H=4` and `W=4` also changes
  the latent count from 32 to 16.

Consequently, the results establish which complete configurations perform best,
but they do not establish that increasing head count, reducing latent count, or
changing model width independently causes the observed changes.

## Recommendation and limitations

Carry forward the 800-epoch `D64-H8-Lmu32-Lproc1-Ldec1-W4` checkpoint when the
sole selection criterion is the observed validation TNR at TPR = 99.99%. It is
the scan winner at **0.390846**.

For a more compute-conscious follow-up, the same configuration at 400 epochs is
the natural alternative: it reaches 0.383057, only 0.007789 below the 800-epoch
result, while using half the maximum training epochs. Actual wall-clock cost was
not analyzed here.

These conclusions are provisional because all runs use the same single seed and
the same validation set. A follow-up scan should first correct or explicitly
control `widening_factor`, then repeat the leading configurations with matched
seeds. Independent test-set evaluation should be deferred until model selection
is complete.

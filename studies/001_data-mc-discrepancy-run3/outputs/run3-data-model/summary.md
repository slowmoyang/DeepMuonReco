Model: Model trained on data

Reference sample: Data (2024C-E, Muon0)

Low-occupancy events: n_dt_seg < 12, n_csc_seg < 30, n_rpc_hit < 20, n_gem_hit < 30

## Occupancy

| Sample                             |   Events |   Good tracks / event |   TrackerMuons / event | Prevalence   | Global muons among TrackerMuons   |   n_dt_seg / event |   n_csc_seg / event |   n_rpc_hit / event |   n_gem_hit / event | Low-occupancy events   | Events without GEM hits   |
|:-----------------------------------|---------:|----------------------:|-----------------------:|:-------------|:----------------------------------|-------------------:|--------------------:|--------------------:|--------------------:|:-----------------------|:--------------------------|
| Simulation (Run3, Single muon gun) |    49000 |                 266.8 |                   5.1  | 1.91%        | 37.0%                             |                4.4 |                11.4 |                 8.8 |                11.7 | 89.6%                  | 0.45%                     |
| Data (2024C-E, Muon0)              |    49000 |                 298.9 |                   7.75 | 2.59%        | 20.0%                             |                6.7 |                15.7 |                26.1 |                78.9 | 6.5%                   | 0.00%                     |

## Operating points

| Target TPR   | Sample                             | Threshold from   | Events        |   Threshold | TPR     | Lost / TrackerMuons   | TPR, global   | TPR, tracker-only   | TNR    | Sent to extrapolation   |
|:-------------|:-----------------------------------|:-----------------|:--------------|------------:|:--------|:----------------------|:--------------|:--------------------|:-------|:------------------------|
| 99.00%       | Simulation (Run3, Single muon gun) | reference        | all           |   0.498047  | 99.090% | 2276 / 250101         | 99.597%       | 98.792%             | 93.08% | 8.69%                   |
| 99.00%       | Simulation (Run3, Single muon gun) | own              | all           |   0.507812  | 99.009% | 2479 / 250101         | 99.587%       | 98.669%             | 93.27% | 8.50%                   |
| 99.00%       | Simulation (Run3, Single muon gun) | reference        | low occupancy |   0.498047  | 99.083% | 1994 / 217515         | 99.589%       | 98.785%             | 93.19% | 8.54%                   |
| 99.00%       | Simulation (Run3, Single muon gun) | reference        | with GEM hits |   0.498047  | 99.287% | 1780 / 249545         | 99.934%       | 98.908%             | 93.06% | 8.71%                   |
| 99.00%       | Simulation (Run3, Single muon gun) | own              | with GEM hits |   0.523438  | 99.019% | 2449 / 249545         | 99.918%       | 98.492%             | 93.59% | 8.18%                   |
| 99.00%       | Data (2024C-E, Muon0)              | reference        | all           |   0.498047  | 99.003% | 3785 / 379769         | 99.839%       | 98.795%             | 88.67% | 13.60%                  |
| 99.00%       | Data (2024C-E, Muon0)              | reference        | low occupancy |   0.498047  | 99.046% | 193 / 20222           | 99.950%       | 98.823%             | 89.98% | 12.09%                  |
| 99.00%       | Data (2024C-E, Muon0)              | reference        | with GEM hits |   0.498047  | 99.003% | 3785 / 379769         | 99.839%       | 98.795%             | 88.67% | 13.60%                  |
| 99.90%       | Simulation (Run3, Single muon gun) | reference        | all           |   0.248047  | 99.779% | 553 / 250101          | 99.736%       | 99.804%             | 88.17% | 13.51%                  |
| 99.90%       | Simulation (Run3, Single muon gun) | own              | all           |   0.0673828 | 99.902% | 244 / 250101          | 99.870%       | 99.921%             | 78.81% | 22.70%                  |
| 99.90%       | Simulation (Run3, Single muon gun) | reference        | low occupancy |   0.248047  | 99.773% | 493 / 217515          | 99.720%       | 99.805%             | 88.37% | 13.28%                  |
| 99.90%       | Simulation (Run3, Single muon gun) | reference        | with GEM hits |   0.248047  | 99.947% | 133 / 249545          | 99.995%       | 99.919%             | 88.14% | 13.55%                  |
| 99.90%       | Simulation (Run3, Single muon gun) | own              | with GEM hits |   0.3125    | 99.900% | 249 / 249545          | 99.989%       | 99.848%             | 89.48% | 12.23%                  |
| 99.90%       | Data (2024C-E, Muon0)              | reference        | all           |   0.248047  | 99.901% | 376 / 379769          | 99.991%       | 99.879%             | 81.09% | 21.01%                  |
| 99.90%       | Data (2024C-E, Muon0)              | reference        | low occupancy |   0.248047  | 99.931% | 14 / 20222            | 100.000%      | 99.914%             | 83.35% | 18.59%                  |
| 99.90%       | Data (2024C-E, Muon0)              | reference        | with GEM hits |   0.248047  | 99.901% | 376 / 379769          | 99.991%       | 99.879%             | 81.09% | 21.01%                  |
| 99.99%       | Simulation (Run3, Single muon gun) | reference        | all           |   0.0593262 | 99.923% | 192 / 250101          | 99.884%       | 99.946%             | 77.02% | 24.45%                  |
| 99.99%       | Simulation (Run3, Single muon gun) | own              | all           |   0.0317383 | 99.990% | 24 / 250101           | 99.987%       | 99.992%             | 49.29% | 51.66%                  |
| 99.99%       | Simulation (Run3, Single muon gun) | reference        | low occupancy |   0.0593262 | 99.919% | 177 / 217515          | 99.874%       | 99.945%             | 77.30% | 24.14%                  |
| 99.99%       | Simulation (Run3, Single muon gun) | reference        | with GEM hits |   0.0593262 | 99.991% | 23 / 249545           | 99.999%       | 99.986%             | 77.07% | 24.41%                  |
| 99.99%       | Simulation (Run3, Single muon gun) | own              | with GEM hits |   0.0673828 | 99.990% | 24 / 249545           | 99.998%       | 99.986%             | 78.83% | 22.68%                  |
| 99.99%       | Data (2024C-E, Muon0)              | reference        | all           |   0.0593262 | 99.991% | 36 / 379769           | 99.997%       | 99.989%             | 66.00% | 35.71%                  |
| 99.99%       | Data (2024C-E, Muon0)              | reference        | low occupancy |   0.0593262 | 99.995% | 1 / 20222             | 100.000%      | 99.994%             | 69.69% | 31.94%                  |
| 99.99%       | Data (2024C-E, Muon0)              | reference        | with GEM hits |   0.0593262 | 99.991% | 36 / 379769           | 99.997%       | 99.989%             | 66.00% | 35.71%                  |

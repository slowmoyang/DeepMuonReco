Model: Model trained on simulation

Reference sample: Simulation (Run3, Single muon gun)

Low-occupancy events: n_dt_seg < 12, n_csc_seg < 30, n_rpc_hit < 20, n_gem_hit < 30

## Occupancy

| Sample                             |   Events |   Good tracks / event |   TrackerMuons / event | Prevalence   | Global muons among TrackerMuons   |   n_dt_seg / event |   n_csc_seg / event |   n_rpc_hit / event |   n_gem_hit / event | Low-occupancy events   | Events without GEM hits   |
|:-----------------------------------|---------:|----------------------:|-----------------------:|:-------------|:----------------------------------|-------------------:|--------------------:|--------------------:|--------------------:|:-----------------------|:--------------------------|
| Simulation (Run3, Single muon gun) |    49000 |                 266.8 |                   5.1  | 1.91%        | 37.0%                             |                4.4 |                11.4 |                 8.8 |                11.7 | 89.6%                  | 0.45%                     |
| Data (2024C-E, Muon0)              |    49000 |                 298.9 |                   7.75 | 2.59%        | 20.0%                             |                6.7 |                15.7 |                26.1 |                78.9 | 6.5%                   | 0.00%                     |

## Operating points

| Target TPR   | Sample                             | Threshold from   | Events        |   Threshold | TPR     | Lost / TrackerMuons   | TPR, global   | TPR, tracker-only   | TNR    | Sent to extrapolation   |
|:-------------|:-----------------------------------|:-----------------|:--------------|------------:|:--------|:----------------------|:--------------|:--------------------|:-------|:------------------------|
| 99.00%       | Simulation (Run3, Single muon gun) | reference        | all           |   0.492188  | 99.018% | 2456 / 250101         | 99.909%       | 98.495%             | 92.81% | 8.95%                   |
| 99.00%       | Simulation (Run3, Single muon gun) | reference        | low occupancy |   0.492188  | 99.046% | 2075 / 217515         | 99.915%       | 98.533%             | 92.96% | 8.76%                   |
| 99.00%       | Simulation (Run3, Single muon gun) | reference        | with GEM hits |   0.492188  | 99.020% | 2446 / 249545         | 99.913%       | 98.497%             | 92.79% | 8.96%                   |
| 99.00%       | Data (2024C-E, Muon0)              | reference        | all           |   0.492188  | 97.095% | 11031 / 379769        | 98.388%       | 96.773%             | 87.91% | 14.29%                  |
| 99.00%       | Data (2024C-E, Muon0)              | own              | all           |   0.365234  | 99.013% | 3747 / 379769         | 99.352%       | 98.929%             | 82.74% | 19.38%                  |
| 99.00%       | Data (2024C-E, Muon0)              | reference        | low occupancy |   0.492188  | 98.175% | 369 / 20222           | 99.374%       | 97.880%             | 88.74% | 13.29%                  |
| 99.00%       | Data (2024C-E, Muon0)              | reference        | with GEM hits |   0.492188  | 97.095% | 11031 / 379769        | 98.388%       | 96.773%             | 87.91% | 14.29%                  |
| 99.00%       | Data (2024C-E, Muon0)              | own              | with GEM hits |   0.365234  | 99.013% | 3747 / 379769         | 99.352%       | 98.929%             | 82.74% | 19.38%                  |
| 99.90%       | Simulation (Run3, Single muon gun) | reference        | all           |   0.298828  | 99.900% | 250 / 250101          | 99.985%       | 99.850%             | 87.31% | 14.36%                  |
| 99.90%       | Simulation (Run3, Single muon gun) | reference        | low occupancy |   0.298828  | 99.906% | 205 / 217515          | 99.985%       | 99.859%             | 87.57% | 14.07%                  |
| 99.90%       | Simulation (Run3, Single muon gun) | reference        | with GEM hits |   0.298828  | 99.901% | 247 / 249545          | 99.986%       | 99.851%             | 87.29% | 14.38%                  |
| 99.90%       | Data (2024C-E, Muon0)              | reference        | all           |   0.298828  | 99.444% | 2113 / 379769         | 99.623%       | 99.399%             | 79.71% | 22.35%                  |
| 99.90%       | Data (2024C-E, Muon0)              | own              | all           |   0.147461  | 99.901% | 376 / 379769          | 99.966%       | 99.885%             | 68.98% | 32.80%                  |
| 99.90%       | Data (2024C-E, Muon0)              | reference        | low occupancy |   0.298828  | 99.763% | 48 / 20222            | 99.850%       | 99.741%             | 81.21% | 20.68%                  |
| 99.90%       | Data (2024C-E, Muon0)              | reference        | with GEM hits |   0.298828  | 99.444% | 2113 / 379769         | 99.623%       | 99.399%             | 79.71% | 22.35%                  |
| 99.90%       | Data (2024C-E, Muon0)              | own              | with GEM hits |   0.147461  | 99.901% | 376 / 379769          | 99.966%       | 99.885%             | 68.98% | 32.80%                  |
| 99.99%       | Simulation (Run3, Single muon gun) | reference        | all           |   0.109863  | 99.990% | 25 / 250101           | 99.998%       | 99.985%             | 75.36% | 26.09%                  |
| 99.99%       | Simulation (Run3, Single muon gun) | reference        | low occupancy |   0.109863  | 99.992% | 17 / 217515           | 99.998%       | 99.989%             | 75.78% | 25.64%                  |
| 99.99%       | Simulation (Run3, Single muon gun) | reference        | with GEM hits |   0.109863  | 99.991% | 23 / 249545           | 99.999%       | 99.986%             | 75.32% | 26.12%                  |
| 99.99%       | Data (2024C-E, Muon0)              | reference        | all           |   0.109863  | 99.949% | 195 / 379769          | 99.984%       | 99.940%             | 63.74% | 37.91%                  |
| 99.99%       | Data (2024C-E, Muon0)              | own              | all           |   0.0644531 | 99.990% | 37 / 379769           | 100.000%      | 99.988%             | 50.76% | 50.55%                  |
| 99.99%       | Data (2024C-E, Muon0)              | reference        | low occupancy |   0.109863  | 99.990% | 2 / 20222             | 100.000%      | 99.988%             | 66.20% | 35.35%                  |
| 99.99%       | Data (2024C-E, Muon0)              | reference        | with GEM hits |   0.109863  | 99.949% | 195 / 379769          | 99.984%       | 99.940%             | 63.74% | 37.91%                  |
| 99.99%       | Data (2024C-E, Muon0)              | own              | with GEM hits |   0.0644531 | 99.990% | 37 / 379769           | 100.000%      | 99.988%             | 50.76% | 50.55%                  |

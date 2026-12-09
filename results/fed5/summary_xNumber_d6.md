# FED-5 / D12: federated tree models over folds and seeds (`results/fed5/trees_*_xNumber_d6.json`)

8-class macro-F1 on the validation block, mean ± sd over runs (folds × seeds); inputs: DATA-6.

## Protocol A (15 runs)

| Split | Central XGBoost | Central RF | Fed XGBoost ensemble | Fed RF ensemble | Local-only RF, mean client | Local-only RF, worst client | Fed RF − local mean: runs higher |
|---|---|---|---|---|---|---|---|
| iid | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.586 ± 0.019 | 0.578 ± 0.019 | 0.555 ± 0.016 | 0.538 ± 0.018 | 15/15 |
| sites | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.520 ± 0.022 | 0.518 ± 0.026 | 0.327 ± 0.020 | 0.244 ± 0.025 | 15/15 |
| sitesfam | 0.615 ± 0.019 | 0.599 ± 0.015 | 0.431 ± 0.027 | 0.450 ± 0.025 | 0.222 ± 0.008 | 0.138 ± 0.018 | 15/15 |

Families with recall exactly 0 under an ensemble (not one row caught), runs out of 15:

- sites, BruteForce: XGBoost ensemble 6, RF ensemble 6
- sitesfam, BruteForce: XGBoost ensemble 1, RF ensemble 1
- sitesfam, DoS: XGBoost ensemble 7, RF ensemble 8
- sitesfam, Web: XGBoost ensemble 5, RF ensemble 4

## Protocol B (15 runs)

| Split | Central XGBoost | Central RF | Fed XGBoost ensemble | Fed RF ensemble | Local-only RF, mean client | Local-only RF, worst client | Fed RF − local mean: runs higher |
|---|---|---|---|---|---|---|---|
| iid | 0.396 ± 0.049 | 0.386 ± 0.066 | 0.374 ± 0.052 | 0.367 ± 0.058 | 0.351 ± 0.068 | 0.307 ± 0.071 | 7/15 |
| sites | 0.396 ± 0.049 | 0.386 ± 0.066 | 0.352 ± 0.054 | 0.348 ± 0.047 | 0.287 ± 0.028 | 0.185 ± 0.042 | 14/15 |
| sitesfam | 0.396 ± 0.049 | 0.386 ± 0.066 | 0.400 ± 0.064 | 0.361 ± 0.075 | 0.217 ± 0.020 | 0.126 ± 0.038 | 14/15 |

Families with recall exactly 0 under an ensemble (not one row caught), runs out of 15:

- iid, DoS: XGBoost ensemble 6, RF ensemble 6
- iid, Mirai: XGBoost ensemble 6, RF ensemble 6
- iid, Spoofing: XGBoost ensemble 12, RF ensemble 12
- sites, BruteForce: XGBoost ensemble 2, RF ensemble 2
- sites, DoS: XGBoost ensemble 9, RF ensemble 11
- sites, Mirai: XGBoost ensemble 7, RF ensemble 7
- sites, Spoofing: XGBoost ensemble 12, RF ensemble 12
- sitesfam, BruteForce: XGBoost ensemble 1, RF ensemble 1
- sitesfam, DoS: XGBoost ensemble 12, RF ensemble 12
- sitesfam, Mirai: XGBoost ensemble 6, RF ensemble 6
- sitesfam, Spoofing: XGBoost ensemble 12, RF ensemble 12
- sitesfam, Web: XGBoost ensemble 0, RF ensemble 1


# PRIV-4 summary (preliminary until the PRIV-4 PR is merged)

220 runs read; missing: 160; outside the plan: 0.

## Fold 0. Test 8-class macro-F1: score at ε = ∞ and loss at each ε (mean over seeds [95% CI])

| Model | Params | ε = ∞ | lost ε = 8 | lost ε = 4 | lost ε = 1 |
|---|---|---|---|---|---|
| `vqc` | 64 | 0.400 | 0.030 [-0.004, 0.063] (n=5) | 0.023 [-0.022, 0.068] (n=5) | 0.030 [-0.021, 0.081] (n=5) |
| `vqc_noent` | 120 | 0.420 | 0.016 [-0.017, 0.048] (n=5) | 0.015 [-0.013, 0.043] (n=5) | 0.055 [0.021, 0.090] (n=5) |
| `rff` | 4104 | 0.459 | 0.027 [0.023, 0.031] (n=5) | 0.027 [0.024, 0.031] (n=5) | 0.032 [0.024, 0.040] (n=5) |
| `logreg` | 72 | 0.406 | 0.029 [0.023, 0.035] (n=5) | 0.030 [0.024, 0.035] (n=5) | 0.033 [0.017, 0.048] (n=5) |
| `mlp_p64` | 59 | 0.388 | 0.026 [-0.005, 0.057] (n=5) | 0.014 [-0.013, 0.040] (n=5) | 0.012 [-0.014, 0.038] (n=5) |
| `mlp_p120` | 127 | 0.432 | 0.038 [-0.018, 0.095] (n=5) | 0.038 [0.001, 0.075] (n=5) | 0.023 [-0.018, 0.065] (n=5) |
| `mlp_p128` | 127 | 0.421 | 0.033 [-0.023, 0.089] (n=5) | 0.031 [-0.020, 0.082] (n=5) | 0.032 [-0.007, 0.070] (n=5) |
| `mlp_p256` | 263 | 0.462 | 0.052 [0.028, 0.077] (n=5) | 0.037 [-0.000, 0.074] (n=5) | 0.062 [0.034, 0.090] (n=5) |
| `mlp_p512` | 518 | 0.483 | 0.038 [-0.000, 0.075] (n=5) | 0.050 [0.012, 0.088] (n=5) | 0.052 [0.012, 0.092] (n=5) |
| `mlp_p1000` | 994 | 0.493 | 0.053 [0.031, 0.075] (n=5) | 0.049 [0.023, 0.074] (n=5) | 0.076 [0.035, 0.117] (n=5) |
| `mlp_p3000` | 3000 | 0.488 | 0.056 [0.014, 0.098] (n=5) | 0.066 [0.024, 0.109] (n=5) | 0.073 [0.028, 0.119] (n=5) |

## Fold 0. Mean detection at 1% FPR: score at ε = ∞ and loss at each ε (mean over seeds [95% CI])

| Model | Params | ε = ∞ | lost ε = 8 | lost ε = 4 | lost ε = 1 |
|---|---|---|---|---|---|
| `vqc` | 64 | 0.588 | 0.009 [-0.028, 0.045] (n=5) | 0.021 [-0.036, 0.078] (n=5) | 0.034 [-0.011, 0.079] (n=5) |
| `vqc_noent` | 120 | 0.622 | 0.011 [-0.010, 0.032] (n=5) | 0.029 [-0.010, 0.069] (n=5) | 0.056 [0.014, 0.098] (n=5) |
| `rff` | 4104 | 0.630 | 0.010 [-0.001, 0.020] (n=5) | 0.012 [0.000, 0.024] (n=5) | 0.014 [0.008, 0.019] (n=5) |
| `logreg` | 72 | 0.625 | 0.009 [0.004, 0.015] (n=5) | 0.009 [0.005, 0.013] (n=5) | 0.008 [-0.000, 0.016] (n=5) |
| `mlp_p64` | 59 | 0.623 | 0.023 [0.006, 0.040] (n=5) | 0.015 [-0.002, 0.033] (n=5) | 0.011 [-0.017, 0.038] (n=5) |
| `mlp_p120` | 127 | 0.637 | 0.021 [0.001, 0.041] (n=5) | 0.008 [-0.008, 0.025] (n=5) | 0.010 [-0.008, 0.028] (n=5) |
| `mlp_p128` | 127 | 0.613 | -0.008 [-0.031, 0.014] (n=5) | -0.009 [-0.028, 0.009] (n=5) | -0.016 [-0.032, 0.001] (n=5) |
| `mlp_p256` | 263 | 0.650 | 0.016 [0.001, 0.032] (n=5) | 0.016 [-0.001, 0.034] (n=5) | 0.037 [0.008, 0.067] (n=5) |
| `mlp_p512` | 518 | 0.655 | 0.015 [0.003, 0.028] (n=5) | 0.021 [0.005, 0.036] (n=5) | 0.022 [0.012, 0.031] (n=5) |
| `mlp_p1000` | 994 | 0.658 | 0.023 [0.010, 0.037] (n=5) | 0.027 [0.017, 0.036] (n=5) | 0.027 [0.018, 0.036] (n=5) |
| `mlp_p3000` | 3000 | 0.662 | 0.063 [0.018, 0.108] (n=5) | 0.051 [0.028, 0.075] (n=5) | 0.536 [0.182, 0.890] (n=5) |

## Missing runs

- vqc eps inf fold 1 seed 0
- vqc eps inf fold 1 seed 1
- vqc eps inf fold 1 seed 2
- vqc eps inf fold 1 seed 3
- vqc eps inf fold 1 seed 4
- vqc eps 8 fold 1 seed 0
- vqc eps 8 fold 1 seed 1
- vqc eps 8 fold 1 seed 2
- vqc eps 8 fold 1 seed 3
- vqc eps 8 fold 1 seed 4
- vqc eps 4 fold 1 seed 0
- vqc eps 4 fold 1 seed 1
- vqc eps 4 fold 1 seed 2
- vqc eps 4 fold 1 seed 3
- vqc eps 4 fold 1 seed 4
- vqc eps 1 fold 1 seed 0
- vqc eps 1 fold 1 seed 1
- vqc eps 1 fold 1 seed 2
- vqc eps 1 fold 1 seed 3
- vqc eps 1 fold 1 seed 4
- mlp_p64 eps inf fold 1 seed 0
- mlp_p64 eps inf fold 1 seed 1
- mlp_p64 eps inf fold 1 seed 2
- mlp_p64 eps inf fold 1 seed 3
- mlp_p64 eps inf fold 1 seed 4
- mlp_p64 eps 8 fold 1 seed 0
- mlp_p64 eps 8 fold 1 seed 1
- mlp_p64 eps 8 fold 1 seed 2
- mlp_p64 eps 8 fold 1 seed 3
- mlp_p64 eps 8 fold 1 seed 4
- mlp_p64 eps 4 fold 1 seed 0
- mlp_p64 eps 4 fold 1 seed 1
- mlp_p64 eps 4 fold 1 seed 2
- mlp_p64 eps 4 fold 1 seed 3
- mlp_p64 eps 4 fold 1 seed 4
- mlp_p64 eps 1 fold 1 seed 0
- mlp_p64 eps 1 fold 1 seed 1
- mlp_p64 eps 1 fold 1 seed 2
- mlp_p64 eps 1 fold 1 seed 3
- mlp_p64 eps 1 fold 1 seed 4
- vqc eps inf fold 2 seed 0
- vqc eps inf fold 2 seed 1
- vqc eps inf fold 2 seed 2
- vqc eps inf fold 2 seed 3
- vqc eps inf fold 2 seed 4
- vqc eps 8 fold 2 seed 0
- vqc eps 8 fold 2 seed 1
- vqc eps 8 fold 2 seed 2
- vqc eps 8 fold 2 seed 3
- vqc eps 8 fold 2 seed 4
- vqc eps 4 fold 2 seed 0
- vqc eps 4 fold 2 seed 1
- vqc eps 4 fold 2 seed 2
- vqc eps 4 fold 2 seed 3
- vqc eps 4 fold 2 seed 4
- vqc eps 1 fold 2 seed 0
- vqc eps 1 fold 2 seed 1
- vqc eps 1 fold 2 seed 2
- vqc eps 1 fold 2 seed 3
- vqc eps 1 fold 2 seed 4
- mlp_p64 eps inf fold 2 seed 0
- mlp_p64 eps inf fold 2 seed 1
- mlp_p64 eps inf fold 2 seed 2
- mlp_p64 eps inf fold 2 seed 3
- mlp_p64 eps inf fold 2 seed 4
- mlp_p64 eps 8 fold 2 seed 0
- mlp_p64 eps 8 fold 2 seed 1
- mlp_p64 eps 8 fold 2 seed 2
- mlp_p64 eps 8 fold 2 seed 3
- mlp_p64 eps 8 fold 2 seed 4
- mlp_p64 eps 4 fold 2 seed 0
- mlp_p64 eps 4 fold 2 seed 1
- mlp_p64 eps 4 fold 2 seed 2
- mlp_p64 eps 4 fold 2 seed 3
- mlp_p64 eps 4 fold 2 seed 4
- mlp_p64 eps 1 fold 2 seed 0
- mlp_p64 eps 1 fold 2 seed 1
- mlp_p64 eps 1 fold 2 seed 2
- mlp_p64 eps 1 fold 2 seed 3
- mlp_p64 eps 1 fold 2 seed 4
- vqc eps inf fold 3 seed 0
- vqc eps inf fold 3 seed 1
- vqc eps inf fold 3 seed 2
- vqc eps inf fold 3 seed 3
- vqc eps inf fold 3 seed 4
- vqc eps 8 fold 3 seed 0
- vqc eps 8 fold 3 seed 1
- vqc eps 8 fold 3 seed 2
- vqc eps 8 fold 3 seed 3
- vqc eps 8 fold 3 seed 4
- vqc eps 4 fold 3 seed 0
- vqc eps 4 fold 3 seed 1
- vqc eps 4 fold 3 seed 2
- vqc eps 4 fold 3 seed 3
- vqc eps 4 fold 3 seed 4
- vqc eps 1 fold 3 seed 0
- vqc eps 1 fold 3 seed 1
- vqc eps 1 fold 3 seed 2
- vqc eps 1 fold 3 seed 3
- vqc eps 1 fold 3 seed 4
- mlp_p64 eps inf fold 3 seed 0
- mlp_p64 eps inf fold 3 seed 1
- mlp_p64 eps inf fold 3 seed 2
- mlp_p64 eps inf fold 3 seed 3
- mlp_p64 eps inf fold 3 seed 4
- mlp_p64 eps 8 fold 3 seed 0
- mlp_p64 eps 8 fold 3 seed 1
- mlp_p64 eps 8 fold 3 seed 2
- mlp_p64 eps 8 fold 3 seed 3
- mlp_p64 eps 8 fold 3 seed 4
- mlp_p64 eps 4 fold 3 seed 0
- mlp_p64 eps 4 fold 3 seed 1
- mlp_p64 eps 4 fold 3 seed 2
- mlp_p64 eps 4 fold 3 seed 3
- mlp_p64 eps 4 fold 3 seed 4
- mlp_p64 eps 1 fold 3 seed 0
- mlp_p64 eps 1 fold 3 seed 1
- mlp_p64 eps 1 fold 3 seed 2
- mlp_p64 eps 1 fold 3 seed 3
- mlp_p64 eps 1 fold 3 seed 4
- vqc eps inf fold 4 seed 0
- vqc eps inf fold 4 seed 1
- vqc eps inf fold 4 seed 2
- vqc eps inf fold 4 seed 3
- vqc eps inf fold 4 seed 4
- vqc eps 8 fold 4 seed 0
- vqc eps 8 fold 4 seed 1
- vqc eps 8 fold 4 seed 2
- vqc eps 8 fold 4 seed 3
- vqc eps 8 fold 4 seed 4
- vqc eps 4 fold 4 seed 0
- vqc eps 4 fold 4 seed 1
- vqc eps 4 fold 4 seed 2
- vqc eps 4 fold 4 seed 3
- vqc eps 4 fold 4 seed 4
- vqc eps 1 fold 4 seed 0
- vqc eps 1 fold 4 seed 1
- vqc eps 1 fold 4 seed 2
- vqc eps 1 fold 4 seed 3
- vqc eps 1 fold 4 seed 4
- mlp_p64 eps inf fold 4 seed 0
- mlp_p64 eps inf fold 4 seed 1
- mlp_p64 eps inf fold 4 seed 2
- mlp_p64 eps inf fold 4 seed 3
- mlp_p64 eps inf fold 4 seed 4
- mlp_p64 eps 8 fold 4 seed 0
- mlp_p64 eps 8 fold 4 seed 1
- mlp_p64 eps 8 fold 4 seed 2
- mlp_p64 eps 8 fold 4 seed 3
- mlp_p64 eps 8 fold 4 seed 4
- mlp_p64 eps 4 fold 4 seed 0
- mlp_p64 eps 4 fold 4 seed 1
- mlp_p64 eps 4 fold 4 seed 2
- mlp_p64 eps 4 fold 4 seed 3
- mlp_p64 eps 4 fold 4 seed 4
- mlp_p64 eps 1 fold 4 seed 0
- mlp_p64 eps 1 fold 4 seed 1
- mlp_p64 eps 1 fold 4 seed 2
- mlp_p64 eps 1 fold 4 seed 3
- mlp_p64 eps 1 fold 4 seed 4

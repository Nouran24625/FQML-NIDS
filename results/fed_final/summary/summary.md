# Federated final runs: summary of `results/fed_final`

480 result files; 720 runs (pooled arms counted once per split); 0 duplicate centralised files from before pooling (identical, used once), 0 unfinished skipped. Mean ± sd over folds and seeds; n = runs.

## 1. Whole test block

Local-only: per-type mean only; its other columns were scored on a per-type sample (a different mix of traffic) and are not comparable.

| model | P | split | arm | n | macro-F1 (8) | no-twin macro-F1 | recall @1% FPR | recall @0.1% FPR | family recall per type | 1,024 shots: macro-F1 | 1,024 shots: recall @1% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp_p64 | A | iid | central | 15 | 0.397 ± 0.057 | 0.391 ± 0.063 | 0.974 ± 0.009 | 0.895 ± 0.196 | 0.604 ± 0.023 | – | – |
| mlp_p64 | A | iid | central_reset | 15 | 0.385 ± 0.052 | 0.379 ± 0.058 | 0.974 ± 0.009 | 0.778 ± 0.302 | 0.612 ± 0.028 | – | – |
| mlp_p64 | A | iid | fedavg | 15 | 0.391 ± 0.054 | 0.385 ± 0.058 | 0.935 ± 0.142 | 0.837 ± 0.227 | 0.617 ± 0.023 | – | – |
| mlp_p64 | A | iid | local | 15 | – | – | – | – | 0.601 ± 0.019 | – | – |
| mlp_p64 | A | sites | central | 15 | 0.397 ± 0.057 | 0.391 ± 0.063 | 0.974 ± 0.009 | 0.895 ± 0.196 | 0.604 ± 0.023 | – | – |
| mlp_p64 | A | sites | central_reset | 15 | 0.385 ± 0.052 | 0.379 ± 0.058 | 0.974 ± 0.009 | 0.778 ± 0.302 | 0.612 ± 0.028 | – | – |
| mlp_p64 | A | sites | fedavg | 15 | 0.358 ± 0.062 | 0.344 ± 0.067 | 0.936 ± 0.116 | 0.711 ± 0.359 | 0.532 ± 0.036 | – | – |
| mlp_p64 | A | sites | local | 15 | – | – | – | – | 0.407 ± 0.025 | – | – |
| mlp_p64 | A | sitesfam | central | 15 | 0.397 ± 0.057 | 0.391 ± 0.063 | 0.974 ± 0.009 | 0.895 ± 0.196 | 0.604 ± 0.023 | – | – |
| mlp_p64 | A | sitesfam | central_reset | 15 | 0.385 ± 0.052 | 0.379 ± 0.058 | 0.974 ± 0.009 | 0.778 ± 0.302 | 0.612 ± 0.028 | – | – |
| mlp_p64 | A | sitesfam | fedavg | 15 | 0.300 ± 0.052 | 0.288 ± 0.054 | 0.974 ± 0.009 | 0.835 ± 0.294 | 0.481 ± 0.045 | – | – |
| mlp_p64 | A | sitesfam | local | 15 | – | – | – | – | 0.358 ± 0.017 | – | – |
| mlp_p64 | B | iid | central | 15 | 0.241 ± 0.067 | 0.229 ± 0.066 | 0.978 ± 0.014 | 0.895 ± 0.251 | 0.392 ± 0.083 | – | – |
| mlp_p64 | B | iid | central_reset | 15 | 0.230 ± 0.069 | 0.223 ± 0.056 | 0.982 ± 0.013 | 0.867 ± 0.283 | 0.399 ± 0.073 | – | – |
| mlp_p64 | B | iid | fedavg | 15 | 0.230 ± 0.091 | 0.220 ± 0.080 | 0.941 ± 0.165 | 0.755 ± 0.390 | 0.372 ± 0.087 | – | – |
| mlp_p64 | B | iid | local | 15 | – | – | – | – | 0.376 ± 0.046 | – | – |
| mlp_p64 | B | sites | central | 15 | 0.241 ± 0.067 | 0.229 ± 0.066 | 0.978 ± 0.014 | 0.895 ± 0.251 | 0.392 ± 0.083 | – | – |
| mlp_p64 | B | sites | central_reset | 15 | 0.230 ± 0.069 | 0.223 ± 0.056 | 0.982 ± 0.013 | 0.867 ± 0.283 | 0.399 ± 0.073 | – | – |
| mlp_p64 | B | sites | fedavg | 15 | 0.232 ± 0.101 | 0.229 ± 0.097 | 0.982 ± 0.014 | 0.519 ± 0.482 | 0.351 ± 0.050 | – | – |
| mlp_p64 | B | sites | local | 15 | – | – | – | – | 0.342 ± 0.023 | – | – |
| mlp_p64 | B | sitesfam | central | 15 | 0.241 ± 0.067 | 0.229 ± 0.066 | 0.978 ± 0.014 | 0.895 ± 0.251 | 0.392 ± 0.083 | – | – |
| mlp_p64 | B | sitesfam | central_reset | 15 | 0.230 ± 0.069 | 0.223 ± 0.056 | 0.982 ± 0.013 | 0.867 ± 0.283 | 0.399 ± 0.073 | – | – |
| mlp_p64 | B | sitesfam | fedavg | 15 | 0.230 ± 0.119 | 0.221 ± 0.112 | 0.895 ± 0.239 | 0.812 ± 0.295 | 0.320 ± 0.107 | – | – |
| mlp_p64 | B | sitesfam | local | 15 | – | – | – | – | 0.294 ± 0.026 | – | – |
| vqc | A | iid | central | 15 | 0.382 ± 0.025 | 0.380 ± 0.029 | 0.945 ± 0.089 | 0.773 ± 0.365 | 0.592 ± 0.039 | 0.369 ± 0.019 | 0.907 ± 0.094 |
| vqc | A | iid | central_reset | 15 | 0.373 ± 0.027 | 0.375 ± 0.033 | 0.898 ± 0.231 | 0.615 ± 0.408 | 0.600 ± 0.037 | 0.365 ± 0.021 | 0.802 ± 0.220 |
| vqc | A | iid | fedavg | 15 | 0.401 ± 0.023 | 0.407 ± 0.026 | 0.965 ± 0.008 | 0.705 ± 0.405 | 0.619 ± 0.033 | 0.383 ± 0.015 | 0.925 ± 0.039 |
| vqc | A | iid | local | 15 | – | – | – | – | 0.604 ± 0.010 | – | – |
| vqc | A | sites | central | 15 | 0.382 ± 0.025 | 0.380 ± 0.029 | 0.945 ± 0.089 | 0.773 ± 0.365 | 0.592 ± 0.039 | 0.369 ± 0.019 | 0.907 ± 0.094 |
| vqc | A | sites | central_reset | 15 | 0.373 ± 0.027 | 0.375 ± 0.033 | 0.898 ± 0.231 | 0.615 ± 0.408 | 0.600 ± 0.037 | 0.365 ± 0.021 | 0.802 ± 0.220 |
| vqc | A | sites | fedavg | 15 | 0.370 ± 0.044 | 0.372 ± 0.038 | 0.812 ± 0.240 | 0.603 ± 0.376 | 0.562 ± 0.050 | 0.364 ± 0.041 | 0.786 ± 0.210 |
| vqc | A | sites | local | 15 | – | – | – | – | 0.433 ± 0.025 | – | – |
| vqc | A | sitesfam | central | 15 | 0.382 ± 0.025 | 0.380 ± 0.029 | 0.945 ± 0.089 | 0.773 ± 0.365 | 0.592 ± 0.039 | 0.369 ± 0.019 | 0.907 ± 0.094 |
| vqc | A | sitesfam | central_reset | 15 | 0.373 ± 0.027 | 0.375 ± 0.033 | 0.898 ± 0.231 | 0.615 ± 0.408 | 0.600 ± 0.037 | 0.365 ± 0.021 | 0.802 ± 0.220 |
| vqc | A | sitesfam | fedavg | 15 | 0.252 ± 0.064 | 0.266 ± 0.059 | 0.443 ± 0.324 | 0.204 ± 0.267 | 0.390 ± 0.102 | 0.232 ± 0.058 | 0.347 ± 0.234 |
| vqc | A | sitesfam | local | 15 | – | – | – | – | 0.364 ± 0.012 | – | – |
| vqc | B | iid | central | 15 | 0.249 ± 0.084 | 0.246 ± 0.081 | 0.814 ± 0.300 | 0.669 ± 0.401 | 0.410 ± 0.078 | 0.249 ± 0.072 | 0.780 ± 0.287 |
| vqc | B | iid | central_reset | 15 | 0.238 ± 0.091 | 0.235 ± 0.078 | 0.914 ± 0.130 | 0.608 ± 0.396 | 0.380 ± 0.066 | 0.241 ± 0.069 | 0.834 ± 0.192 |
| vqc | B | iid | fedavg | 15 | 0.243 ± 0.083 | 0.241 ± 0.076 | 0.750 ± 0.357 | 0.666 ± 0.403 | 0.393 ± 0.075 | 0.238 ± 0.074 | 0.706 ± 0.328 |
| vqc | B | iid | local | 15 | – | – | – | – | 0.398 ± 0.059 | – | – |
| vqc | B | sites | central | 15 | 0.249 ± 0.084 | 0.246 ± 0.081 | 0.814 ± 0.300 | 0.669 ± 0.401 | 0.410 ± 0.078 | 0.249 ± 0.072 | 0.780 ± 0.287 |
| vqc | B | sites | central_reset | 15 | 0.238 ± 0.091 | 0.235 ± 0.078 | 0.914 ± 0.130 | 0.608 ± 0.396 | 0.380 ± 0.066 | 0.241 ± 0.069 | 0.834 ± 0.192 |
| vqc | B | sites | fedavg | 15 | 0.242 ± 0.104 | 0.240 ± 0.101 | 0.728 ± 0.353 | 0.431 ± 0.436 | 0.364 ± 0.113 | 0.233 ± 0.090 | 0.698 ± 0.341 |
| vqc | B | sites | local | 15 | – | – | – | – | 0.345 ± 0.060 | – | – |
| vqc | B | sitesfam | central | 15 | 0.249 ± 0.084 | 0.246 ± 0.081 | 0.814 ± 0.300 | 0.669 ± 0.401 | 0.410 ± 0.078 | 0.249 ± 0.072 | 0.780 ± 0.287 |
| vqc | B | sitesfam | central_reset | 15 | 0.238 ± 0.091 | 0.235 ± 0.078 | 0.914 ± 0.130 | 0.608 ± 0.396 | 0.380 ± 0.066 | 0.241 ± 0.069 | 0.834 ± 0.192 |
| vqc | B | sitesfam | fedavg | 15 | 0.198 ± 0.125 | 0.202 ± 0.125 | 0.264 ± 0.355 | 0.135 ± 0.211 | 0.274 ± 0.126 | 0.181 ± 0.105 | 0.249 ± 0.278 |
| vqc | B | sitesfam | local | 15 | – | – | – | – | 0.290 ± 0.046 | – | – |

## 2. Attack types a site never held

Per site: mean over the attack types of the test block that the site had no training rows of; then the mean over sites. FedAvg vs local-only: paired on fold and seed, margin 0.02.

| model | P | split | arm | n | right family | detected @1% FPR | FedAvg − local: family | FedAvg − local: detected |
|---|---|---|---|---|---|---|---|---|
| mlp_p64 | A | sites | central | 15 | 0.609 ± 0.024 | 0.611 ± 0.016 |  |  |
| mlp_p64 | A | sites | central_reset | 15 | 0.617 ± 0.029 | 0.608 ± 0.017 |  |  |
| mlp_p64 | A | sites | fedavg | 15 | 0.530 ± 0.041 | 0.597 ± 0.058 | +0.229 (15/15 higher, 0/15 lower) | +0.040 (8/15 higher, 1/15 lower) |
| mlp_p64 | A | sites | local | 15 | 0.301 ± 0.021 | 0.557 ± 0.072 |  |  |
| mlp_p64 | A | sitesfam | central | 15 | 0.557 ± 0.028 | 0.561 ± 0.017 |  |  |
| mlp_p64 | A | sitesfam | central_reset | 15 | 0.568 ± 0.035 | 0.557 ± 0.018 |  |  |
| mlp_p64 | A | sitesfam | fedavg | 15 | 0.391 ± 0.050 | 0.556 ± 0.021 | +0.391 (15/15 higher, 0/15 lower) | +0.053 (10/15 higher, 0/15 lower) |
| mlp_p64 | A | sitesfam | local | 15 | 0.000 ± 0.000 | 0.504 ± 0.055 |  |  |
| mlp_p64 | B | sites | central | 15 | 0.423 ± 0.097 | 0.574 ± 0.078 |  |  |
| mlp_p64 | B | sites | central_reset | 15 | 0.429 ± 0.083 | 0.584 ± 0.074 |  |  |
| mlp_p64 | B | sites | fedavg | 15 | 0.378 ± 0.058 | 0.581 ± 0.069 | +0.048 (11/15 higher, 1/15 lower) | +0.034 (10/15 higher, 0/15 lower) |
| mlp_p64 | B | sites | local | 15 | 0.330 ± 0.022 | 0.547 ± 0.072 |  |  |
| mlp_p64 | B | sitesfam | central | 15 | 0.425 ± 0.097 | 0.577 ± 0.076 |  |  |
| mlp_p64 | B | sitesfam | central_reset | 15 | 0.432 ± 0.083 | 0.587 ± 0.074 |  |  |
| mlp_p64 | B | sitesfam | fedavg | 15 | 0.328 ± 0.127 | 0.557 ± 0.101 | +0.058 (8/15 higher, 1/15 lower) | +0.019 (12/15 higher, 2/15 lower) |
| mlp_p64 | B | sitesfam | local | 15 | 0.270 ± 0.026 | 0.538 ± 0.068 |  |  |
| vqc | A | sites | central | 15 | 0.597 ± 0.035 | 0.562 ± 0.030 |  |  |
| vqc | A | sites | central_reset | 15 | 0.604 ± 0.033 | 0.538 ± 0.094 |  |  |
| vqc | A | sites | fedavg | 15 | 0.559 ± 0.052 | 0.501 ± 0.098 | +0.227 (15/15 higher, 0/15 lower) | +0.075 (12/15 higher, 1/15 lower) |
| vqc | A | sites | local | 15 | 0.333 ± 0.029 | 0.426 ± 0.050 |  |  |
| vqc | A | sitesfam | central | 15 | 0.560 ± 0.023 | 0.511 ± 0.035 |  |  |
| vqc | A | sitesfam | central_reset | 15 | 0.568 ± 0.022 | 0.487 ± 0.091 |  |  |
| vqc | A | sitesfam | fedavg | 15 | 0.324 ± 0.101 | 0.281 ± 0.133 | +0.324 (15/15 higher, 0/15 lower) | -0.041 (7/15 higher, 7/15 lower) |
| vqc | A | sitesfam | local | 15 | 0.000 ± 0.000 | 0.322 ± 0.047 |  |  |
| vqc | B | sites | central | 15 | 0.438 ± 0.087 | 0.468 ± 0.122 |  |  |
| vqc | B | sites | central_reset | 15 | 0.406 ± 0.070 | 0.501 ± 0.082 |  |  |
| vqc | B | sites | fedavg | 15 | 0.391 ± 0.124 | 0.425 ± 0.162 | +0.057 (6/15 higher, 5/15 lower) | +0.024 (10/15 higher, 5/15 lower) |
| vqc | B | sites | local | 15 | 0.335 ± 0.061 | 0.401 ± 0.100 |  |  |
| vqc | B | sitesfam | central | 15 | 0.441 ± 0.087 | 0.472 ± 0.124 |  |  |
| vqc | B | sitesfam | central_reset | 15 | 0.408 ± 0.071 | 0.504 ± 0.084 |  |  |
| vqc | B | sitesfam | fedavg | 15 | 0.291 ± 0.141 | 0.212 ± 0.163 | +0.026 (7/15 higher, 7/15 lower) | -0.167 (2/15 higher, 12/15 lower) |
| vqc | B | sitesfam | local | 15 | 0.266 ± 0.044 | 0.379 ± 0.081 |  |  |

## 3. Protocol B: attack types no site trained on

| model | split | arm | n | right family | detected @1% FPR |
|---|---|---|---|---|---|
| mlp_p64 | iid | central | 15 | 0.461 ± 0.112 | 0.620 ± 0.074 |
| mlp_p64 | iid | central_reset | 15 | 0.467 ± 0.094 | 0.630 ± 0.073 |
| mlp_p64 | iid | fedavg | 15 | 0.433 ± 0.098 | 0.615 ± 0.100 |
| mlp_p64 | iid | local | 15 | 0.439 ± 0.059 | 0.609 ± 0.076 |
| mlp_p64 | sites | central | 15 | 0.461 ± 0.112 | 0.620 ± 0.074 |
| mlp_p64 | sites | central_reset | 15 | 0.467 ± 0.094 | 0.630 ± 0.073 |
| mlp_p64 | sites | fedavg | 15 | 0.412 ± 0.068 | 0.628 ± 0.068 |
| mlp_p64 | sites | local | 15 | 0.363 ± 0.026 | 0.592 ± 0.072 |
| mlp_p64 | sitesfam | central | 15 | 0.461 ± 0.112 | 0.620 ± 0.074 |
| mlp_p64 | sitesfam | central_reset | 15 | 0.467 ± 0.094 | 0.630 ± 0.073 |
| mlp_p64 | sitesfam | fedavg | 15 | 0.340 ± 0.153 | 0.597 ± 0.104 |
| mlp_p64 | sitesfam | local | 15 | 0.297 ± 0.032 | 0.578 ± 0.070 |
| vqc | iid | central | 15 | 0.476 ± 0.101 | 0.509 ± 0.135 |
| vqc | iid | central_reset | 15 | 0.440 ± 0.078 | 0.545 ± 0.091 |
| vqc | iid | fedavg | 15 | 0.454 ± 0.097 | 0.492 ± 0.162 |
| vqc | iid | local | 15 | 0.459 ± 0.082 | 0.458 ± 0.147 |
| vqc | sites | central | 15 | 0.476 ± 0.101 | 0.509 ± 0.135 |
| vqc | sites | central_reset | 15 | 0.440 ± 0.078 | 0.545 ± 0.091 |
| vqc | sites | fedavg | 15 | 0.428 ± 0.143 | 0.462 ± 0.177 |
| vqc | sites | local | 15 | 0.369 ± 0.073 | 0.435 ± 0.111 |
| vqc | sitesfam | central | 15 | 0.476 ± 0.101 | 0.509 ± 0.135 |
| vqc | sitesfam | central_reset | 15 | 0.440 ± 0.078 | 0.545 ± 0.091 |
| vqc | sitesfam | fedavg | 15 | 0.313 ± 0.160 | 0.229 ± 0.178 |
| vqc | sitesfam | local | 15 | 0.293 ± 0.054 | 0.407 ± 0.090 |

## 4. VQC − mlp_p64 (paired on fold and seed)

| P | split | arm | n | macro-F1 | recall @1% FPR | never held: right family |
|---|---|---|---|---|---|---|
| A | iid | central | 15 | -0.015 (4/15 higher, 8/15 lower) | -0.029 (1/15 higher, 1/15 lower) | – |
| A | iid | central_reset | 15 | -0.012 (3/15 higher, 6/15 lower) | -0.076 (0/15 higher, 4/15 lower) | – |
| A | iid | fedavg | 15 | +0.010 (6/15 higher, 6/15 lower) | +0.030 (1/15 higher, 1/15 lower) | – |
| A | iid | local | 0 | – | – | – |
| A | sites | central | 15 | -0.015 (4/15 higher, 8/15 lower) | -0.029 (1/15 higher, 1/15 lower) | -0.012 (3/15 higher, 7/15 lower) |
| A | sites | central_reset | 15 | -0.012 (3/15 higher, 6/15 lower) | -0.076 (0/15 higher, 4/15 lower) | -0.013 (3/15 higher, 5/15 lower) |
| A | sites | fedavg | 15 | +0.012 (7/15 higher, 5/15 lower) | -0.124 (2/15 higher, 5/15 lower) | +0.030 (11/15 higher, 3/15 lower) |
| A | sites | local | 0 | – | – | +0.032 (11/15 higher, 0/15 lower) |
| A | sitesfam | central | 15 | -0.015 (4/15 higher, 8/15 lower) | -0.029 (1/15 higher, 1/15 lower) | +0.004 (5/15 higher, 6/15 lower) |
| A | sitesfam | central_reset | 15 | -0.012 (3/15 higher, 6/15 lower) | -0.076 (0/15 higher, 4/15 lower) | -0.000 (3/15 higher, 3/15 lower) |
| A | sitesfam | fedavg | 15 | -0.048 (3/15 higher, 10/15 lower) | -0.531 (0/15 higher, 15/15 lower) | -0.067 (3/15 higher, 10/15 lower) |
| A | sitesfam | local | 0 | – | – | +0.000 (0/15 higher, 0/15 lower) |
| B | iid | central | 15 | +0.008 (6/15 higher, 6/15 lower) | -0.164 (1/15 higher, 7/15 lower) | +0.014 (8/15 higher, 4/15 lower) |
| B | iid | central_reset | 15 | +0.008 (6/15 higher, 7/15 lower) | -0.068 (0/15 higher, 7/15 lower) | -0.027 (6/15 higher, 6/15 lower) |
| B | iid | fedavg | 15 | +0.013 (7/15 higher, 6/15 lower) | -0.191 (1/15 higher, 5/15 lower) | +0.021 (5/15 higher, 3/15 lower) |
| B | iid | local | 0 | – | – | +0.020 (8/15 higher, 3/15 lower) |
| B | sites | central | 15 | +0.008 (6/15 higher, 6/15 lower) | -0.164 (1/15 higher, 7/15 lower) | +0.015 (8/15 higher, 3/15 lower) |
| B | sites | central_reset | 15 | +0.008 (6/15 higher, 7/15 lower) | -0.068 (0/15 higher, 7/15 lower) | -0.023 (6/15 higher, 5/15 lower) |
| B | sites | fedavg | 15 | +0.011 (5/15 higher, 5/15 lower) | -0.254 (0/15 higher, 9/15 lower) | +0.014 (6/15 higher, 8/15 lower) |
| B | sites | local | 0 | – | – | +0.005 (8/15 higher, 6/15 lower) |
| B | sitesfam | central | 15 | +0.008 (6/15 higher, 6/15 lower) | -0.164 (1/15 higher, 7/15 lower) | +0.015 (8/15 higher, 3/15 lower) |
| B | sitesfam | central_reset | 15 | +0.008 (6/15 higher, 7/15 lower) | -0.068 (0/15 higher, 7/15 lower) | -0.023 (6/15 higher, 5/15 lower) |
| B | sitesfam | fedavg | 15 | -0.032 (4/15 higher, 9/15 lower) | -0.631 (1/15 higher, 14/15 lower) | -0.036 (5/15 higher, 8/15 lower) |
| B | sitesfam | local | 0 | – | – | -0.004 (4/15 higher, 5/15 lower) |

## 5. Optimizer check on IID sites

FedAvg starts a fresh Adam every round; `central_reset` trains the pooled rows on the same schedule. If FedAvg is close to `central_reset` and both are below `central`, the IID gap is the optimizer, not federation.

| model | P | n | central | central_reset | fedavg | fedavg − central_reset | central − central_reset |
|---|---|---|---|---|---|---|---|
| mlp_p64 | A | 15 | 0.397 ± 0.057 | 0.385 ± 0.052 | 0.391 ± 0.054 | +0.006 (5/15 higher, 3/15 lower) | +0.012 (3/15 higher, 0/15 lower) |
| mlp_p64 | B | 15 | 0.241 ± 0.067 | 0.230 ± 0.069 | 0.230 ± 0.091 | -0.000 (6/15 higher, 3/15 lower) | +0.010 (3/15 higher, 3/15 lower) |
| vqc | A | 15 | 0.382 ± 0.025 | 0.373 ± 0.027 | 0.401 ± 0.023 | +0.029 (6/15 higher, 0/15 lower) | +0.009 (4/15 higher, 1/15 lower) |
| vqc | B | 15 | 0.249 ± 0.084 | 0.238 ± 0.091 | 0.243 ± 0.083 | +0.005 (2/15 higher, 4/15 lower) | +0.011 (4/15 higher, 2/15 lower) |

Learning rates: mlp_p64 0.0009014 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-mlp_p64-c8.top8-A-f0.json)); mlp_p64 0.003281 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-mlp_p64-c8.top8-A-f4.json)); mlp_p64 0.006429 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-mlp_p64-c8.top8-A-f1.json)); mlp_p64 0.006429 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-mlp_p64-c8.top8-A-f2.json)); mlp_p64 0.006429 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-mlp_p64-c8.top8-A-f3.json)); mlp_p64 0.006429 (EXP-0 tuning (protocol A majority)); vqc 0.01784 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-vqc-c8.top8-A-f3.json)); vqc 0.02008 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-vqc-c8.top8-A-f4.json)); vqc 0.02127 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-vqc-c8.top8-A-f0.json)); vqc 0.03974 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-vqc-c8.top8-A-f1.json)); vqc 0.03974 (EXP-0 tuning (/workspace/results/e0/tuning/E0-ciciot2023-vqc-c8.top8-A-f2.json)); vqc 0.03974 (EXP-0 tuning (protocol A majority))


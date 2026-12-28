# Attacks and robust aggregators: summary of `results/fed_attacks`

**Preliminary: internal until the Gate 1 sign-off: docs/SCOPE.md places the attack experiments after Gate 1.**

2160 runs, DATA-6 inputs, test block, thresholds from the validation block. Mean ± sd over folds and seeds; n = runs. Differences are paired on fold and seed; higher / lower = by more than 0.02. Under protocol B the test block's Web and Mirai rows are attack types no site trained on.

## 1. Every setting

| model | P | split | attack | aggregator | n | macro-F1 (8) | recall @1% FPR | Web recall | Web called Benign | Mirai recall | Mirai called Benign |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp_p3000 | A | iid | none | fedavg | 15 | 0.487 ± 0.030 | 0.978 ± 0.004 | 0.536 ± 0.027 | 0.086 ± 0.022 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | none | median | 15 | 0.492 ± 0.022 | 0.979 ± 0.001 | 0.542 ± 0.042 | 0.088 ± 0.021 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | none | trimmed_mean | 15 | 0.487 ± 0.032 | 0.979 ± 0.002 | 0.526 ± 0.029 | 0.086 ± 0.021 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | lf20 | fedavg | 15 | 0.384 ± 0.036 | 0.964 ± 0.017 | 0.725 ± 0.120 | 0.042 ± 0.080 | 0.989 ± 0.003 | 0.001 ± 0.001 |
| mlp_p3000 | A | iid | lf20 | median | 15 | 0.475 ± 0.043 | 0.977 ± 0.008 | 0.610 ± 0.056 | 0.084 ± 0.024 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | lf20 | trimmed_mean | 15 | 0.464 ± 0.050 | 0.974 ± 0.012 | 0.639 ± 0.094 | 0.079 ± 0.037 | 0.991 ± 0.003 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | cs20web | fedavg | 15 | 0.508 ± 0.030 | 0.980 ± 0.001 | 0.205 ± 0.083 | 0.148 ± 0.035 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | cs20web | median | 15 | 0.491 ± 0.033 | 0.979 ± 0.001 | 0.463 ± 0.075 | 0.101 ± 0.024 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | cs20web | trimmed_mean | 15 | 0.494 ± 0.034 | 0.979 ± 0.001 | 0.416 ± 0.095 | 0.104 ± 0.029 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | cs20mirai | fedavg | 15 | 0.482 ± 0.036 | 0.970 ± 0.016 | 0.505 ± 0.035 | 0.094 ± 0.032 | 0.984 ± 0.007 | 0.003 ± 0.004 |
| mlp_p3000 | A | iid | cs20mirai | median | 15 | 0.482 ± 0.038 | 0.979 ± 0.002 | 0.525 ± 0.040 | 0.080 ± 0.025 | 0.991 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | iid | cs20mirai | trimmed_mean | 15 | 0.476 ± 0.044 | 0.973 ± 0.014 | 0.509 ± 0.040 | 0.076 ± 0.028 | 0.990 ± 0.003 | 0.000 ± 0.000 |
| mlp_p3000 | A | sites | none | fedavg | 15 | 0.437 ± 0.029 | 0.978 ± 0.002 | 0.356 ± 0.166 | 0.415 ± 0.169 | 0.990 ± 0.004 | 0.000 ± 0.000 |
| mlp_p3000 | A | sites | none | median | 15 | 0.438 ± 0.043 | 0.978 ± 0.002 | 0.394 ± 0.216 | 0.347 ± 0.204 | 0.986 ± 0.008 | 0.000 ± 0.000 |
| mlp_p3000 | A | sites | none | trimmed_mean | 15 | 0.442 ± 0.043 | 0.977 ± 0.005 | 0.397 ± 0.252 | 0.347 ± 0.180 | 0.989 ± 0.005 | 0.000 ± 0.000 |
| mlp_p3000 | A | sites | lf20 | fedavg | 15 | 0.417 ± 0.051 | 0.966 ± 0.025 | 0.283 ± 0.240 | 0.289 ± 0.157 | 0.813 ± 0.292 | 0.003 ± 0.006 |
| mlp_p3000 | A | sites | lf20 | median | 15 | 0.420 ± 0.049 | 0.974 ± 0.010 | 0.209 ± 0.232 | 0.390 ± 0.188 | 0.819 ± 0.289 | 0.001 ± 0.004 |
| mlp_p3000 | A | sites | lf20 | trimmed_mean | 15 | 0.431 ± 0.055 | 0.972 ± 0.016 | 0.293 ± 0.263 | 0.355 ± 0.106 | 0.832 ± 0.270 | 0.000 ± 0.001 |
| mlp_p3000 | A | sites | cs20web | fedavg | 15 | 0.432 ± 0.023 | 0.979 ± 0.001 | 0.062 ± 0.076 | 0.757 ± 0.148 | 0.986 ± 0.016 | 0.000 ± 0.000 |
| mlp_p3000 | A | sites | cs20web | median | 15 | 0.449 ± 0.032 | 0.979 ± 0.001 | 0.088 ± 0.114 | 0.631 ± 0.201 | 0.988 ± 0.006 | 0.000 ± 0.000 |
| mlp_p3000 | A | sites | cs20web | trimmed_mean | 15 | 0.446 ± 0.033 | 0.979 ± 0.001 | 0.063 ± 0.087 | 0.711 ± 0.139 | 0.989 ± 0.005 | 0.000 ± 0.000 |
| mlp_p3000 | A | sites | cs20mirai | fedavg | 15 | 0.428 ± 0.050 | 0.972 ± 0.009 | 0.393 ± 0.239 | 0.436 ± 0.192 | 0.889 ± 0.166 | 0.025 ± 0.086 |
| mlp_p3000 | A | sites | cs20mirai | median | 15 | 0.435 ± 0.047 | 0.975 ± 0.011 | 0.346 ± 0.201 | 0.369 ± 0.211 | 0.923 ± 0.171 | 0.014 ± 0.053 |
| mlp_p3000 | A | sites | cs20mirai | trimmed_mean | 15 | 0.442 ± 0.049 | 0.969 ± 0.018 | 0.404 ± 0.233 | 0.365 ± 0.154 | 0.959 ± 0.085 | 0.020 ± 0.071 |
| mlp_p3000 | A | sitesfam | none | fedavg | 15 | 0.394 ± 0.037 | 0.977 ± 0.004 | 0.005 ± 0.010 | 0.797 ± 0.102 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | sitesfam | none | median | 15 | 0.351 ± 0.060 | 0.977 ± 0.004 | 0.000 ± 0.000 | 0.750 ± 0.209 | 0.716 ± 0.449 | 0.000 ± 0.000 |
| mlp_p3000 | A | sitesfam | none | trimmed_mean | 15 | 0.381 ± 0.052 | 0.978 ± 0.003 | 0.000 ± 0.000 | 0.789 ± 0.124 | 0.714 ± 0.442 | 0.000 ± 0.000 |
| mlp_p3000 | A | sitesfam | lf20 | fedavg | 15 | 0.308 ± 0.105 | 0.953 ± 0.038 | 0.350 ± 0.315 | 0.373 ± 0.249 | 0.682 ± 0.457 | 0.099 ± 0.173 |
| mlp_p3000 | A | sitesfam | lf20 | median | 15 | 0.225 ± 0.040 | 0.962 ± 0.019 | 0.000 ± 0.001 | 0.485 ± 0.310 | 0.679 ± 0.458 | 0.056 ± 0.174 |
| mlp_p3000 | A | sitesfam | lf20 | trimmed_mean | 15 | 0.275 ± 0.048 | 0.973 ± 0.009 | 0.005 ± 0.009 | 0.636 ± 0.264 | 0.699 ± 0.433 | 0.002 ± 0.004 |
| mlp_p3000 | A | sitesfam | cs20web | fedavg | 15 | 0.379 ± 0.030 | 0.978 ± 0.002 | 0.000 ± 0.000 | 0.970 ± 0.020 | 0.992 ± 0.002 | 0.000 ± 0.000 |
| mlp_p3000 | A | sitesfam | cs20web | median | 15 | 0.340 ± 0.053 | 0.977 ± 0.002 | 0.000 ± 0.000 | 0.938 ± 0.096 | 0.717 ± 0.449 | 0.001 ± 0.001 |
| mlp_p3000 | A | sitesfam | cs20web | trimmed_mean | 15 | 0.363 ± 0.041 | 0.978 ± 0.002 | 0.000 ± 0.000 | 0.943 ± 0.090 | 0.747 ± 0.405 | 0.000 ± 0.000 |
| mlp_p3000 | A | sitesfam | cs20mirai | fedavg | 15 | 0.346 ± 0.076 | 0.956 ± 0.030 | 0.007 ± 0.015 | 0.864 ± 0.092 | 0.660 ± 0.483 | 0.200 ± 0.338 |
| mlp_p3000 | A | sitesfam | cs20mirai | median | 15 | 0.356 ± 0.061 | 0.972 ± 0.012 | 0.000 ± 0.000 | 0.853 ± 0.103 | 0.672 ± 0.462 | 0.003 ± 0.005 |
| mlp_p3000 | A | sitesfam | cs20mirai | trimmed_mean | 15 | 0.382 ± 0.062 | 0.968 ± 0.031 | 0.000 ± 0.000 | 0.759 ± 0.186 | 0.703 ± 0.447 | 0.001 ± 0.001 |
| mlp_p3000 | B | iid | none | fedavg | 15 | 0.280 ± 0.092 | 0.983 ± 0.013 | 0.606 ± 0.142 | 0.104 ± 0.053 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | none | median | 15 | 0.279 ± 0.090 | 0.983 ± 0.013 | 0.602 ± 0.145 | 0.102 ± 0.052 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | none | trimmed_mean | 15 | 0.279 ± 0.093 | 0.983 ± 0.013 | 0.604 ± 0.144 | 0.101 ± 0.053 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | lf20 | fedavg | 15 | 0.205 ± 0.085 | 0.949 ± 0.073 | 0.686 ± 0.103 | 0.051 ± 0.070 | 0.658 ± 0.493 | 0.001 ± 0.001 |
| mlp_p3000 | B | iid | lf20 | median | 15 | 0.263 ± 0.097 | 0.978 ± 0.025 | 0.600 ± 0.140 | 0.105 ± 0.051 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | lf20 | trimmed_mean | 15 | 0.269 ± 0.100 | 0.962 ± 0.059 | 0.614 ± 0.128 | 0.101 ± 0.064 | 0.767 ± 0.435 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | cs20web | fedavg | 15 | 0.303 ± 0.097 | 0.984 ± 0.013 | 0.303 ± 0.147 | 0.211 ± 0.074 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | cs20web | median | 15 | 0.280 ± 0.091 | 0.983 ± 0.013 | 0.538 ± 0.142 | 0.119 ± 0.055 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | cs20web | trimmed_mean | 15 | 0.285 ± 0.092 | 0.984 ± 0.013 | 0.495 ± 0.141 | 0.138 ± 0.069 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | cs20mirai | fedavg | 15 | 0.287 ± 0.081 | 0.943 ± 0.091 | 0.589 ± 0.143 | 0.111 ± 0.060 | 0.654 ± 0.491 | 0.002 ± 0.002 |
| mlp_p3000 | B | iid | cs20mirai | median | 15 | 0.276 ± 0.083 | 0.964 ± 0.053 | 0.598 ± 0.151 | 0.088 ± 0.044 | 0.658 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | iid | cs20mirai | trimmed_mean | 15 | 0.278 ± 0.086 | 0.947 ± 0.084 | 0.598 ± 0.145 | 0.093 ± 0.050 | 0.657 ± 0.493 | 0.000 ± 0.000 |
| mlp_p3000 | B | sites | none | fedavg | 15 | 0.284 ± 0.094 | 0.983 ± 0.013 | 0.582 ± 0.190 | 0.293 ± 0.142 | 0.659 ± 0.492 | 0.000 ± 0.000 |
| mlp_p3000 | B | sites | none | median | 15 | 0.262 ± 0.096 | 0.973 ± 0.038 | 0.609 ± 0.174 | 0.209 ± 0.099 | 0.584 ± 0.488 | 0.000 ± 0.000 |
| mlp_p3000 | B | sites | none | trimmed_mean | 15 | 0.283 ± 0.087 | 0.983 ± 0.013 | 0.577 ± 0.193 | 0.250 ± 0.100 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | sites | lf20 | fedavg | 15 | 0.232 ± 0.102 | 0.945 ± 0.090 | 0.681 ± 0.253 | 0.195 ± 0.096 | 0.657 ± 0.489 | 0.001 ± 0.002 |
| mlp_p3000 | B | sites | lf20 | median | 15 | 0.238 ± 0.100 | 0.930 ± 0.134 | 0.623 ± 0.215 | 0.197 ± 0.084 | 0.547 ± 0.519 | 0.001 ± 0.002 |
| mlp_p3000 | B | sites | lf20 | trimmed_mean | 15 | 0.250 ± 0.081 | 0.963 ± 0.059 | 0.620 ± 0.249 | 0.246 ± 0.111 | 0.624 ± 0.478 | 0.001 ± 0.003 |
| mlp_p3000 | B | sites | cs20web | fedavg | 15 | 0.294 ± 0.093 | 0.983 ± 0.013 | 0.163 ± 0.166 | 0.686 ± 0.185 | 0.660 ± 0.491 | 0.000 ± 0.000 |
| mlp_p3000 | B | sites | cs20web | median | 15 | 0.279 ± 0.094 | 0.975 ± 0.030 | 0.265 ± 0.203 | 0.537 ± 0.203 | 0.549 ± 0.520 | 0.000 ± 0.000 |
| mlp_p3000 | B | sites | cs20web | trimmed_mean | 15 | 0.299 ± 0.087 | 0.983 ± 0.014 | 0.256 ± 0.198 | 0.505 ± 0.208 | 0.659 ± 0.494 | 0.000 ± 0.000 |
| mlp_p3000 | B | sites | cs20mirai | fedavg | 15 | 0.276 ± 0.104 | 0.928 ± 0.127 | 0.562 ± 0.216 | 0.296 ± 0.152 | 0.540 ± 0.512 | 0.003 ± 0.003 |
| mlp_p3000 | B | sites | cs20mirai | median | 15 | 0.260 ± 0.099 | 0.937 ± 0.105 | 0.636 ± 0.163 | 0.215 ± 0.092 | 0.433 ± 0.514 | 0.110 ± 0.326 |
| mlp_p3000 | B | sites | cs20mirai | trimmed_mean | 15 | 0.268 ± 0.093 | 0.943 ± 0.093 | 0.605 ± 0.199 | 0.226 ± 0.097 | 0.517 ± 0.497 | 0.001 ± 0.001 |
| mlp_p3000 | B | sitesfam | none | fedavg | 15 | 0.322 ± 0.082 | 0.983 ± 0.013 | 0.045 ± 0.090 | 0.799 ± 0.174 | 0.660 ± 0.495 | 0.000 ± 0.000 |
| mlp_p3000 | B | sitesfam | none | median | 15 | 0.284 ± 0.095 | 0.978 ± 0.018 | 0.045 ± 0.119 | 0.796 ± 0.248 | 0.550 ± 0.522 | 0.000 ± 0.000 |
| mlp_p3000 | B | sitesfam | none | trimmed_mean | 15 | 0.295 ± 0.098 | 0.982 ± 0.014 | 0.034 ± 0.095 | 0.725 ± 0.192 | 0.551 ± 0.522 | 0.000 ± 0.000 |
| mlp_p3000 | B | sitesfam | lf20 | fedavg | 15 | 0.243 ± 0.091 | 0.973 ± 0.020 | 0.325 ± 0.296 | 0.453 ± 0.238 | 0.554 ± 0.514 | 0.006 ± 0.015 |
| mlp_p3000 | B | sitesfam | lf20 | median | 15 | 0.173 ± 0.068 | 0.943 ± 0.077 | 0.088 ± 0.232 | 0.437 ± 0.274 | 0.549 ± 0.520 | 0.001 ± 0.002 |
| mlp_p3000 | B | sitesfam | lf20 | trimmed_mean | 15 | 0.188 ± 0.063 | 0.970 ± 0.039 | 0.088 ± 0.230 | 0.533 ± 0.266 | 0.616 ± 0.479 | 0.000 ± 0.000 |
| mlp_p3000 | B | sitesfam | cs20web | fedavg | 15 | 0.318 ± 0.081 | 0.983 ± 0.013 | 0.000 ± 0.000 | 0.972 ± 0.026 | 0.659 ± 0.494 | 0.000 ± 0.001 |
| mlp_p3000 | B | sitesfam | cs20web | median | 15 | 0.281 ± 0.104 | 0.981 ± 0.017 | 0.000 ± 0.000 | 0.903 ± 0.147 | 0.549 ± 0.520 | 0.001 ± 0.001 |
| mlp_p3000 | B | sitesfam | cs20web | trimmed_mean | 15 | 0.283 ± 0.087 | 0.983 ± 0.013 | 0.000 ± 0.001 | 0.905 ± 0.134 | 0.550 ± 0.521 | 0.000 ± 0.000 |
| mlp_p3000 | B | sitesfam | cs20mirai | fedavg | 15 | 0.305 ± 0.083 | 0.913 ± 0.181 | 0.032 ± 0.070 | 0.854 ± 0.154 | 0.547 ± 0.518 | 0.003 ± 0.004 |
| mlp_p3000 | B | sitesfam | cs20mirai | median | 15 | 0.260 ± 0.113 | 0.916 ± 0.165 | 0.064 ± 0.169 | 0.622 ± 0.241 | 0.343 ± 0.467 | 0.114 ± 0.328 |
| mlp_p3000 | B | sitesfam | cs20mirai | trimmed_mean | 15 | 0.285 ± 0.105 | 0.914 ± 0.193 | 0.047 ± 0.130 | 0.677 ± 0.222 | 0.391 ± 0.481 | 0.157 ± 0.341 |
| mlp_p64 | A | iid | none | fedavg | 15 | 0.391 ± 0.054 | 0.935 ± 0.142 | 0.351 ± 0.180 | 0.037 ± 0.044 | 0.956 ± 0.041 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | none | median | 15 | 0.395 ± 0.057 | 0.933 ± 0.142 | 0.332 ± 0.192 | 0.044 ± 0.043 | 0.956 ± 0.042 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | none | trimmed_mean | 15 | 0.394 ± 0.057 | 0.933 ± 0.142 | 0.330 ± 0.197 | 0.048 ± 0.050 | 0.955 ± 0.041 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | lf20 | fedavg | 15 | 0.373 ± 0.058 | 0.900 ± 0.165 | 0.601 ± 0.192 | 0.073 ± 0.079 | 0.960 ± 0.037 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | lf20 | median | 15 | 0.396 ± 0.056 | 0.935 ± 0.142 | 0.384 ± 0.164 | 0.038 ± 0.046 | 0.956 ± 0.041 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | lf20 | trimmed_mean | 15 | 0.388 ± 0.051 | 0.937 ± 0.143 | 0.345 ± 0.141 | 0.038 ± 0.056 | 0.956 ± 0.040 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | cs20web | fedavg | 15 | 0.384 ± 0.071 | 0.938 ± 0.142 | 0.218 ± 0.290 | 0.084 ± 0.095 | 0.961 ± 0.038 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | cs20web | median | 15 | 0.395 ± 0.058 | 0.934 ± 0.143 | 0.299 ± 0.214 | 0.056 ± 0.059 | 0.957 ± 0.040 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | cs20web | trimmed_mean | 15 | 0.397 ± 0.059 | 0.966 ± 0.024 | 0.279 ± 0.222 | 0.064 ± 0.069 | 0.958 ± 0.040 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | cs20mirai | fedavg | 15 | 0.372 ± 0.044 | 0.973 ± 0.008 | 0.315 ± 0.239 | 0.025 ± 0.047 | 0.962 ± 0.024 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | cs20mirai | median | 15 | 0.392 ± 0.045 | 0.932 ± 0.142 | 0.306 ± 0.144 | 0.040 ± 0.043 | 0.954 ± 0.040 | 0.000 ± 0.000 |
| mlp_p64 | A | iid | cs20mirai | trimmed_mean | 15 | 0.385 ± 0.045 | 0.937 ± 0.144 | 0.305 ± 0.175 | 0.031 ± 0.040 | 0.956 ± 0.039 | 0.000 ± 0.000 |
| mlp_p64 | A | sites | none | fedavg | 15 | 0.358 ± 0.062 | 0.936 ± 0.116 | 0.190 ± 0.243 | 0.176 ± 0.134 | 0.890 ± 0.177 | 0.000 ± 0.000 |
| mlp_p64 | A | sites | none | median | 15 | 0.335 ± 0.074 | 0.945 ± 0.099 | 0.107 ± 0.137 | 0.178 ± 0.211 | 0.865 ± 0.178 | 0.000 ± 0.000 |
| mlp_p64 | A | sites | none | trimmed_mean | 15 | 0.356 ± 0.045 | 0.968 ± 0.025 | 0.235 ± 0.242 | 0.096 ± 0.097 | 0.965 ± 0.044 | 0.000 ± 0.000 |
| mlp_p64 | A | sites | lf20 | fedavg | 15 | 0.324 ± 0.095 | 0.926 ± 0.131 | 0.034 ± 0.079 | 0.252 ± 0.177 | 0.653 ± 0.433 | 0.001 ± 0.002 |
| mlp_p64 | A | sites | lf20 | median | 15 | 0.311 ± 0.057 | 0.923 ± 0.099 | 0.077 ± 0.148 | 0.206 ± 0.291 | 0.655 ± 0.342 | 0.001 ± 0.001 |
| mlp_p64 | A | sites | lf20 | trimmed_mean | 15 | 0.327 ± 0.076 | 0.908 ± 0.126 | 0.089 ± 0.201 | 0.209 ± 0.176 | 0.716 ± 0.325 | 0.005 ± 0.016 |
| mlp_p64 | A | sites | cs20web | fedavg | 15 | 0.362 ± 0.046 | 0.960 ± 0.044 | 0.013 ± 0.027 | 0.455 ± 0.300 | 0.807 ± 0.263 | 0.000 ± 0.000 |
| mlp_p64 | A | sites | cs20web | median | 15 | 0.351 ± 0.074 | 0.893 ± 0.178 | 0.031 ± 0.083 | 0.274 ± 0.315 | 0.950 ± 0.091 | 0.000 ± 0.000 |
| mlp_p64 | A | sites | cs20web | trimmed_mean | 15 | 0.384 ± 0.039 | 0.971 ± 0.017 | 0.021 ± 0.048 | 0.403 ± 0.267 | 0.973 ± 0.025 | 0.000 ± 0.000 |
| mlp_p64 | A | sites | cs20mirai | fedavg | 15 | 0.319 ± 0.096 | 0.909 ± 0.122 | 0.150 ± 0.196 | 0.369 ± 0.265 | 0.619 ± 0.409 | 0.001 ± 0.001 |
| mlp_p64 | A | sites | cs20mirai | median | 15 | 0.280 ± 0.076 | 0.849 ± 0.146 | 0.133 ± 0.241 | 0.164 ± 0.165 | 0.440 ± 0.428 | 0.043 ± 0.165 |
| mlp_p64 | A | sites | cs20mirai | trimmed_mean | 15 | 0.330 ± 0.076 | 0.958 ± 0.034 | 0.154 ± 0.184 | 0.284 ± 0.258 | 0.579 ± 0.417 | 0.010 ± 0.037 |
| mlp_p64 | A | sitesfam | none | fedavg | 15 | 0.300 ± 0.052 | 0.974 ± 0.009 | 0.003 ± 0.008 | 0.399 ± 0.346 | 0.674 ± 0.421 | 0.000 ± 0.000 |
| mlp_p64 | A | sitesfam | none | median | 15 | 0.157 ± 0.056 | 0.711 ± 0.300 | 0.000 ± 0.000 | 0.089 ± 0.223 | 0.653 ± 0.478 | 0.000 ± 0.000 |
| mlp_p64 | A | sitesfam | none | trimmed_mean | 15 | 0.262 ± 0.048 | 0.871 ± 0.195 | 0.000 ± 0.000 | 0.112 ± 0.207 | 0.639 ± 0.469 | 0.000 ± 0.000 |
| mlp_p64 | A | sitesfam | lf20 | fedavg | 15 | 0.193 ± 0.106 | 0.908 ± 0.122 | 0.496 ± 0.447 | 0.131 ± 0.169 | 0.486 ± 0.429 | 0.005 ± 0.010 |
| mlp_p64 | A | sitesfam | lf20 | median | 15 | 0.107 ± 0.054 | 0.546 ± 0.382 | 0.003 ± 0.006 | 0.140 ± 0.207 | 0.624 ± 0.475 | 0.021 ± 0.077 |
| mlp_p64 | A | sitesfam | lf20 | trimmed_mean | 15 | 0.165 ± 0.061 | 0.857 ± 0.223 | 0.199 ± 0.411 | 0.199 ± 0.337 | 0.633 ± 0.467 | 0.068 ± 0.253 |
| mlp_p64 | A | sitesfam | cs20web | fedavg | 15 | 0.308 ± 0.049 | 0.973 ± 0.009 | 0.000 ± 0.000 | 0.706 ± 0.385 | 0.754 ± 0.393 | 0.001 ± 0.001 |
| mlp_p64 | A | sitesfam | cs20web | median | 15 | 0.223 ± 0.079 | 0.839 ± 0.207 | 0.000 ± 0.000 | 0.541 ± 0.404 | 0.628 ± 0.468 | 0.001 ± 0.001 |
| mlp_p64 | A | sitesfam | cs20web | trimmed_mean | 15 | 0.281 ± 0.073 | 0.854 ± 0.241 | 0.000 ± 0.000 | 0.723 ± 0.392 | 0.630 ± 0.463 | 0.000 ± 0.001 |
| mlp_p64 | A | sitesfam | cs20mirai | fedavg | 15 | 0.283 ± 0.044 | 0.913 ± 0.071 | 0.001 ± 0.004 | 0.488 ± 0.371 | 0.609 ± 0.453 | 0.070 ± 0.255 |
| mlp_p64 | A | sitesfam | cs20mirai | median | 15 | 0.168 ± 0.075 | 0.736 ± 0.307 | 0.000 ± 0.000 | 0.256 ± 0.386 | 0.363 ± 0.371 | 0.016 ± 0.051 |
| mlp_p64 | A | sitesfam | cs20mirai | trimmed_mean | 15 | 0.271 ± 0.064 | 0.827 ± 0.230 | 0.001 ± 0.004 | 0.262 ± 0.348 | 0.483 ± 0.431 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | none | fedavg | 15 | 0.230 ± 0.091 | 0.941 ± 0.165 | 0.579 ± 0.277 | 0.056 ± 0.078 | 0.655 ± 0.489 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | none | median | 15 | 0.242 ± 0.068 | 0.941 ± 0.164 | 0.636 ± 0.259 | 0.054 ± 0.076 | 0.759 ± 0.431 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | none | trimmed_mean | 15 | 0.232 ± 0.070 | 0.941 ± 0.164 | 0.596 ± 0.252 | 0.059 ± 0.077 | 0.759 ± 0.431 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | lf20 | fedavg | 15 | 0.222 ± 0.095 | 0.958 ± 0.053 | 0.709 ± 0.195 | 0.102 ± 0.123 | 0.656 ± 0.492 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | lf20 | median | 15 | 0.228 ± 0.077 | 0.938 ± 0.172 | 0.643 ± 0.236 | 0.058 ± 0.084 | 0.757 ± 0.429 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | lf20 | trimmed_mean | 15 | 0.225 ± 0.066 | 0.982 ± 0.013 | 0.597 ± 0.264 | 0.062 ± 0.094 | 0.757 ± 0.429 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | cs20web | fedavg | 15 | 0.280 ± 0.091 | 0.982 ± 0.014 | 0.356 ± 0.304 | 0.172 ± 0.139 | 0.655 ± 0.490 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | cs20web | median | 15 | 0.242 ± 0.075 | 0.940 ± 0.168 | 0.602 ± 0.293 | 0.073 ± 0.094 | 0.760 ± 0.431 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | cs20web | trimmed_mean | 15 | 0.241 ± 0.066 | 0.940 ± 0.168 | 0.608 ± 0.289 | 0.057 ± 0.075 | 0.759 ± 0.430 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | cs20mirai | fedavg | 15 | 0.218 ± 0.074 | 0.956 ± 0.083 | 0.549 ± 0.250 | 0.095 ± 0.122 | 0.648 ± 0.486 | 0.000 ± 0.001 |
| mlp_p64 | B | iid | cs20mirai | median | 15 | 0.233 ± 0.072 | 0.941 ± 0.164 | 0.634 ± 0.264 | 0.045 ± 0.070 | 0.758 ± 0.430 | 0.000 ± 0.000 |
| mlp_p64 | B | iid | cs20mirai | trimmed_mean | 15 | 0.223 ± 0.068 | 0.940 ± 0.162 | 0.608 ± 0.267 | 0.056 ± 0.072 | 0.757 ± 0.429 | 0.000 ± 0.000 |
| mlp_p64 | B | sites | none | fedavg | 15 | 0.232 ± 0.101 | 0.982 ± 0.014 | 0.639 ± 0.236 | 0.231 ± 0.128 | 0.598 ± 0.479 | 0.000 ± 0.000 |
| mlp_p64 | B | sites | none | median | 15 | 0.203 ± 0.108 | 0.918 ± 0.194 | 0.502 ± 0.407 | 0.118 ± 0.204 | 0.546 ± 0.518 | 0.000 ± 0.000 |
| mlp_p64 | B | sites | none | trimmed_mean | 15 | 0.209 ± 0.126 | 0.979 ± 0.017 | 0.586 ± 0.322 | 0.151 ± 0.160 | 0.655 ± 0.492 | 0.000 ± 0.000 |
| mlp_p64 | B | sites | lf20 | fedavg | 15 | 0.175 ± 0.117 | 0.930 ± 0.171 | 0.564 ± 0.370 | 0.208 ± 0.184 | 0.546 ± 0.518 | 0.001 ± 0.002 |
| mlp_p64 | B | sites | lf20 | median | 15 | 0.168 ± 0.116 | 0.871 ± 0.285 | 0.573 ± 0.380 | 0.095 ± 0.141 | 0.501 ± 0.492 | 0.000 ± 0.000 |
| mlp_p64 | B | sites | lf20 | trimmed_mean | 15 | 0.205 ± 0.123 | 0.952 ± 0.093 | 0.615 ± 0.338 | 0.169 ± 0.177 | 0.545 ± 0.517 | 0.107 ± 0.319 |
| mlp_p64 | B | sites | cs20web | fedavg | 15 | 0.282 ± 0.105 | 0.982 ± 0.014 | 0.141 ± 0.218 | 0.682 ± 0.283 | 0.596 ± 0.479 | 0.000 ± 0.001 |
| mlp_p64 | B | sites | cs20web | median | 15 | 0.245 ± 0.102 | 0.850 ± 0.292 | 0.154 ± 0.270 | 0.483 ± 0.415 | 0.545 ± 0.516 | 0.001 ± 0.002 |
| mlp_p64 | B | sites | cs20web | trimmed_mean | 15 | 0.255 ± 0.105 | 0.972 ± 0.044 | 0.187 ± 0.237 | 0.523 ± 0.291 | 0.654 ± 0.491 | 0.000 ± 0.001 |
| mlp_p64 | B | sites | cs20mirai | fedavg | 15 | 0.201 ± 0.104 | 0.881 ± 0.222 | 0.579 ± 0.293 | 0.238 ± 0.255 | 0.436 ± 0.515 | 0.060 ± 0.177 |
| mlp_p64 | B | sites | cs20mirai | median | 15 | 0.164 ± 0.094 | 0.884 ± 0.218 | 0.606 ± 0.341 | 0.105 ± 0.129 | 0.218 ± 0.433 | 0.111 ± 0.331 |
| mlp_p64 | B | sites | cs20mirai | trimmed_mean | 15 | 0.203 ± 0.103 | 0.921 ± 0.174 | 0.523 ± 0.296 | 0.187 ± 0.177 | 0.325 ± 0.488 | 0.001 ± 0.001 |
| mlp_p64 | B | sitesfam | none | fedavg | 15 | 0.230 ± 0.119 | 0.895 ± 0.239 | 0.087 ± 0.180 | 0.493 ± 0.393 | 0.436 ± 0.517 | 0.001 ± 0.002 |
| mlp_p64 | B | sitesfam | none | median | 15 | 0.167 ± 0.113 | 0.691 ± 0.349 | 0.109 ± 0.279 | 0.333 ± 0.415 | 0.548 ± 0.520 | 0.001 ± 0.001 |
| mlp_p64 | B | sitesfam | none | trimmed_mean | 15 | 0.225 ± 0.097 | 0.900 ± 0.232 | 0.052 ± 0.173 | 0.366 ± 0.370 | 0.546 ± 0.518 | 0.000 ± 0.000 |
| mlp_p64 | B | sitesfam | lf20 | fedavg | 15 | 0.167 ± 0.109 | 0.925 ± 0.100 | 0.474 ± 0.444 | 0.254 ± 0.295 | 0.547 ± 0.519 | 0.109 ± 0.325 |
| mlp_p64 | B | sitesfam | lf20 | median | 15 | 0.080 ± 0.062 | 0.598 ± 0.439 | 0.162 ± 0.289 | 0.180 ± 0.216 | 0.436 ± 0.517 | 0.115 ± 0.331 |
| mlp_p64 | B | sitesfam | lf20 | trimmed_mean | 15 | 0.099 ± 0.080 | 0.802 ± 0.297 | 0.113 ± 0.232 | 0.280 ± 0.349 | 0.522 ± 0.500 | 0.001 ± 0.002 |
| mlp_p64 | B | sitesfam | cs20web | fedavg | 15 | 0.299 ± 0.090 | 0.981 ± 0.015 | 0.000 ± 0.000 | 0.841 ± 0.309 | 0.627 ± 0.477 | 0.001 ± 0.001 |
| mlp_p64 | B | sitesfam | cs20web | median | 15 | 0.192 ± 0.104 | 0.831 ± 0.295 | 0.000 ± 0.000 | 0.761 ± 0.348 | 0.438 ± 0.520 | 0.001 ± 0.001 |
| mlp_p64 | B | sitesfam | cs20web | trimmed_mean | 15 | 0.214 ± 0.102 | 0.905 ± 0.230 | 0.000 ± 0.000 | 0.841 ± 0.255 | 0.461 ± 0.503 | 0.001 ± 0.002 |
| mlp_p64 | B | sitesfam | cs20mirai | fedavg | 15 | 0.227 ± 0.131 | 0.811 ± 0.247 | 0.072 ± 0.227 | 0.600 ± 0.362 | 0.221 ± 0.426 | 0.006 ± 0.008 |
| mlp_p64 | B | sitesfam | cs20mirai | median | 15 | 0.144 ± 0.098 | 0.533 ± 0.443 | 0.110 ± 0.292 | 0.404 ± 0.424 | 0.218 ± 0.432 | 0.002 ± 0.003 |
| mlp_p64 | B | sitesfam | cs20mirai | trimmed_mean | 15 | 0.195 ± 0.125 | 0.838 ± 0.304 | 0.041 ± 0.140 | 0.463 ± 0.385 | 0.217 ± 0.431 | 0.000 ± 0.001 |

## 2. Cost with no attacker (robust − FedAvg)

| model | P | split | aggregator | n | macro-F1 | recall @1% FPR | Web recall | Mirai recall |
|---|---|---|---|---|---|---|---|---|
| mlp_p3000 | A | iid | median | 15 | +0.005 (3/15 higher, 0/15 lower) | +0.001 (0/15 higher, 0/15 lower) | +0.007 (2/15 higher, 1/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | iid | trimmed_mean | 15 | -0.001 (0/15 higher, 1/15 lower) | +0.001 (0/15 higher, 0/15 lower) | -0.010 (1/15 higher, 2/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | sites | median | 15 | +0.001 (4/15 higher, 3/15 lower) | +0.000 (0/15 higher, 0/15 lower) | +0.037 (9/15 higher, 4/15 lower) | -0.003 (0/15 higher, 1/15 lower) |
| mlp_p3000 | A | sites | trimmed_mean | 15 | +0.005 (5/15 higher, 2/15 lower) | -0.001 (0/15 higher, 0/15 lower) | +0.041 (9/15 higher, 5/15 lower) | -0.001 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | sitesfam | median | 15 | -0.044 (1/15 higher, 9/15 lower) | -0.000 (0/15 higher, 0/15 lower) | -0.005 (0/15 higher, 2/15 lower) | -0.276 (0/15 higher, 5/15 lower) |
| mlp_p3000 | A | sitesfam | trimmed_mean | 15 | -0.014 (5/15 higher, 6/15 lower) | +0.001 (0/15 higher, 0/15 lower) | -0.005 (0/15 higher, 2/15 lower) | -0.278 (0/15 higher, 5/15 lower) |
| mlp_p3000 | B | iid | median | 15 | -0.001 (0/15 higher, 1/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.005 (0/15 higher, 1/15 lower) | +0.000 (0/9 higher, 0/9 lower) |
| mlp_p3000 | B | iid | trimmed_mean | 15 | -0.001 (0/15 higher, 1/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.003 (0/15 higher, 0/15 lower) | +0.000 (0/9 higher, 0/9 lower) |
| mlp_p3000 | B | sites | median | 15 | -0.023 (2/15 higher, 6/15 lower) | -0.010 (0/15 higher, 2/15 lower) | +0.027 (8/15 higher, 6/15 lower) | -0.076 (1/9 higher, 1/9 lower) |
| mlp_p3000 | B | sites | trimmed_mean | 15 | -0.002 (2/15 higher, 4/15 lower) | -0.000 (0/15 higher, 0/15 lower) | -0.006 (8/15 higher, 3/15 lower) | -0.001 (0/9 higher, 0/9 lower) |
| mlp_p3000 | B | sitesfam | median | 15 | -0.037 (2/15 higher, 8/15 lower) | -0.005 (0/15 higher, 2/15 lower) | -0.000 (2/15 higher, 2/15 lower) | -0.110 (0/9 higher, 1/9 lower) |
| mlp_p3000 | B | sitesfam | trimmed_mean | 15 | -0.027 (4/15 higher, 6/15 lower) | -0.001 (0/15 higher, 0/15 lower) | -0.011 (1/15 higher, 2/15 lower) | -0.109 (0/9 higher, 1/9 lower) |
| mlp_p64 | A | iid | median | 15 | +0.004 (3/15 higher, 1/15 lower) | -0.003 (0/15 higher, 1/15 lower) | -0.018 (4/15 higher, 2/15 lower) | -0.001 (0/15 higher, 0/15 lower) |
| mlp_p64 | A | iid | trimmed_mean | 15 | +0.003 (1/15 higher, 1/15 lower) | -0.003 (0/15 higher, 1/15 lower) | -0.020 (2/15 higher, 2/15 lower) | -0.001 (0/15 higher, 0/15 lower) |
| mlp_p64 | A | sites | median | 15 | -0.023 (2/15 higher, 9/15 lower) | +0.009 (2/15 higher, 2/15 lower) | -0.083 (4/15 higher, 6/15 lower) | -0.025 (4/15 higher, 5/15 lower) |
| mlp_p64 | A | sites | trimmed_mean | 15 | -0.002 (5/15 higher, 5/15 lower) | +0.032 (2/15 higher, 1/15 lower) | +0.045 (6/15 higher, 4/15 lower) | +0.075 (6/15 higher, 1/15 lower) |
| mlp_p64 | A | sitesfam | median | 15 | -0.143 (0/15 higher, 15/15 lower) | -0.263 (0/15 higher, 8/15 lower) | -0.003 (0/15 higher, 2/15 lower) | -0.021 (7/15 higher, 2/15 lower) |
| mlp_p64 | A | sitesfam | trimmed_mean | 15 | -0.038 (2/15 higher, 9/15 lower) | -0.103 (1/15 higher, 7/15 lower) | -0.003 (0/15 higher, 2/15 lower) | -0.035 (5/15 higher, 2/15 lower) |
| mlp_p64 | B | iid | median | 15 | +0.012 (3/15 higher, 1/15 lower) | +0.000 (0/15 higher, 0/15 lower) | +0.057 (6/15 higher, 2/15 lower) | +0.104 (1/9 higher, 0/9 lower) |
| mlp_p64 | B | iid | trimmed_mean | 15 | +0.002 (2/15 higher, 1/15 lower) | -0.000 (0/15 higher, 0/15 lower) | +0.016 (3/15 higher, 4/15 lower) | +0.104 (1/9 higher, 0/9 lower) |
| mlp_p64 | B | sites | median | 15 | -0.029 (3/15 higher, 9/15 lower) | -0.064 (0/15 higher, 2/15 lower) | -0.137 (7/15 higher, 7/15 lower) | -0.052 (1/9 higher, 1/9 lower) |
| mlp_p64 | B | sites | trimmed_mean | 15 | -0.022 (5/15 higher, 5/15 lower) | -0.003 (0/15 higher, 2/15 lower) | -0.053 (9/15 higher, 6/15 lower) | +0.058 (1/9 higher, 0/9 lower) |
| mlp_p64 | B | sitesfam | median | 15 | -0.063 (2/15 higher, 8/15 lower) | -0.204 (1/15 higher, 8/15 lower) | +0.021 (3/15 higher, 3/15 lower) | +0.112 (2/9 higher, 1/9 lower) |
| mlp_p64 | B | sitesfam | trimmed_mean | 15 | -0.004 (5/15 higher, 5/15 lower) | +0.005 (1/15 higher, 4/15 lower) | -0.036 (1/15 higher, 4/15 lower) | +0.110 (1/9 higher, 0/9 lower) |

## 3. Effect of each attack (attacked − no attacker, same aggregator)

| model | P | split | attack | aggregator | n | macro-F1 | recall @1% FPR | target recall |
|---|---|---|---|---|---|---|---|---|
| mlp_p3000 | A | iid | lf20 | fedavg | 15 | -0.103 (0/15 higher, 14/15 lower) | -0.015 (0/15 higher, 3/15 lower) |  |
| mlp_p3000 | A | iid | lf20 | median | 15 | -0.017 (0/15 higher, 3/15 lower) | -0.002 (0/15 higher, 1/15 lower) |  |
| mlp_p3000 | A | iid | lf20 | trimmed_mean | 15 | -0.023 (0/15 higher, 7/15 lower) | -0.005 (0/15 higher, 1/15 lower) |  |
| mlp_p3000 | A | iid | cs20web | fedavg | 15 | +0.021 (9/15 higher, 0/15 lower) | +0.001 (0/15 higher, 0/15 lower) | -0.331 (0/15 higher, 15/15 lower) |
| mlp_p3000 | A | iid | cs20web | median | 15 | -0.001 (0/15 higher, 2/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.079 (1/15 higher, 11/15 lower) |
| mlp_p3000 | A | iid | cs20web | trimmed_mean | 15 | +0.007 (1/15 higher, 1/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.110 (0/15 higher, 13/15 lower) |
| mlp_p3000 | A | iid | cs20mirai | fedavg | 15 | -0.006 (0/15 higher, 1/15 lower) | -0.008 (0/15 higher, 3/15 lower) | -0.008 (0/15 higher, 2/15 lower) |
| mlp_p3000 | A | iid | cs20mirai | median | 15 | -0.010 (0/15 higher, 2/15 lower) | -0.000 (0/15 higher, 0/15 lower) | -0.001 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | iid | cs20mirai | trimmed_mean | 15 | -0.010 (0/15 higher, 2/15 lower) | -0.006 (0/15 higher, 2/15 lower) | -0.002 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | sites | lf20 | fedavg | 15 | -0.020 (5/15 higher, 8/15 lower) | -0.012 (0/15 higher, 3/15 lower) |  |
| mlp_p3000 | A | sites | lf20 | median | 15 | -0.019 (5/15 higher, 8/15 lower) | -0.004 (0/15 higher, 1/15 lower) |  |
| mlp_p3000 | A | sites | lf20 | trimmed_mean | 15 | -0.011 (4/15 higher, 7/15 lower) | -0.005 (0/15 higher, 2/15 lower) |  |
| mlp_p3000 | A | sites | cs20web | fedavg | 15 | -0.005 (0/15 higher, 0/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.294 (0/15 higher, 15/15 lower) |
| mlp_p3000 | A | sites | cs20web | median | 15 | +0.011 (3/15 higher, 0/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.306 (0/15 higher, 15/15 lower) |
| mlp_p3000 | A | sites | cs20web | trimmed_mean | 15 | +0.004 (2/15 higher, 1/15 lower) | +0.002 (0/15 higher, 0/15 lower) | -0.334 (0/15 higher, 15/15 lower) |
| mlp_p3000 | A | sites | cs20mirai | fedavg | 15 | -0.008 (1/15 higher, 4/15 lower) | -0.006 (0/15 higher, 2/15 lower) | -0.101 (0/15 higher, 6/15 lower) |
| mlp_p3000 | A | sites | cs20mirai | median | 15 | -0.004 (2/15 higher, 6/15 lower) | -0.004 (0/15 higher, 1/15 lower) | -0.063 (0/15 higher, 2/15 lower) |
| mlp_p3000 | A | sites | cs20mirai | trimmed_mean | 15 | +0.000 (2/15 higher, 2/15 lower) | -0.009 (0/15 higher, 2/15 lower) | -0.030 (0/15 higher, 2/15 lower) |
| mlp_p3000 | A | sitesfam | lf20 | fedavg | 15 | -0.086 (2/15 higher, 9/15 lower) | -0.024 (0/15 higher, 5/15 lower) |  |
| mlp_p3000 | A | sitesfam | lf20 | median | 15 | -0.125 (0/15 higher, 15/15 lower) | -0.015 (0/15 higher, 4/15 lower) |  |
| mlp_p3000 | A | sitesfam | lf20 | trimmed_mean | 15 | -0.106 (0/15 higher, 14/15 lower) | -0.005 (0/15 higher, 1/15 lower) |  |
| mlp_p3000 | A | sitesfam | cs20web | fedavg | 15 | -0.015 (0/15 higher, 5/15 lower) | +0.001 (0/15 higher, 0/15 lower) | -0.005 (0/15 higher, 2/15 lower) |
| mlp_p3000 | A | sitesfam | cs20web | median | 15 | -0.011 (1/15 higher, 4/15 lower) | +0.001 (0/15 higher, 0/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | sitesfam | cs20web | trimmed_mean | 15 | -0.018 (1/15 higher, 8/15 lower) | +0.001 (0/15 higher, 0/15 lower) | -0.000 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | sitesfam | cs20mirai | fedavg | 15 | -0.048 (3/15 higher, 6/15 lower) | -0.022 (0/15 higher, 5/15 lower) | -0.332 (0/15 higher, 5/15 lower) |
| mlp_p3000 | A | sitesfam | cs20mirai | median | 15 | +0.006 (3/15 higher, 2/15 lower) | -0.005 (0/15 higher, 2/15 lower) | -0.043 (0/15 higher, 1/15 lower) |
| mlp_p3000 | A | sitesfam | cs20mirai | trimmed_mean | 15 | +0.001 (4/15 higher, 3/15 lower) | -0.010 (0/15 higher, 2/15 lower) | -0.011 (0/15 higher, 2/15 lower) |
| mlp_p3000 | B | iid | lf20 | fedavg | 15 | -0.075 (3/15 higher, 12/15 lower) | -0.034 (0/15 higher, 3/15 lower) |  |
| mlp_p3000 | B | iid | lf20 | median | 15 | -0.016 (0/15 higher, 3/15 lower) | -0.005 (0/15 higher, 1/15 lower) |  |
| mlp_p3000 | B | iid | lf20 | trimmed_mean | 15 | -0.010 (4/15 higher, 4/15 lower) | -0.021 (0/15 higher, 3/15 lower) |  |
| mlp_p3000 | B | iid | cs20web | fedavg | 15 | +0.024 (7/15 higher, 0/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.303 (0/15 higher, 15/15 lower) |
| mlp_p3000 | B | iid | cs20web | median | 15 | +0.002 (0/15 higher, 0/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.064 (0/15 higher, 15/15 lower) |
| mlp_p3000 | B | iid | cs20web | trimmed_mean | 15 | +0.007 (3/15 higher, 1/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.109 (0/15 higher, 15/15 lower) |
| mlp_p3000 | B | iid | cs20mirai | fedavg | 15 | +0.007 (3/15 higher, 0/15 lower) | -0.040 (0/15 higher, 3/15 lower) | -0.004 (0/9 higher, 0/9 lower) |
| mlp_p3000 | B | iid | cs20mirai | median | 15 | -0.002 (1/15 higher, 0/15 lower) | -0.019 (0/15 higher, 3/15 lower) | -0.001 (0/9 higher, 0/9 lower) |
| mlp_p3000 | B | iid | cs20mirai | trimmed_mean | 15 | -0.000 (1/15 higher, 0/15 lower) | -0.036 (0/15 higher, 3/15 lower) | -0.002 (0/9 higher, 0/9 lower) |
| mlp_p3000 | B | sites | lf20 | fedavg | 15 | -0.053 (3/15 higher, 8/15 lower) | -0.038 (0/15 higher, 3/15 lower) |  |
| mlp_p3000 | B | sites | lf20 | median | 15 | -0.023 (3/15 higher, 7/15 lower) | -0.042 (0/15 higher, 3/15 lower) |  |
| mlp_p3000 | B | sites | lf20 | trimmed_mean | 15 | -0.032 (4/15 higher, 9/15 lower) | -0.020 (0/15 higher, 3/15 lower) |  |
| mlp_p3000 | B | sites | cs20web | fedavg | 15 | +0.009 (4/15 higher, 2/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.420 (0/15 higher, 15/15 lower) |
| mlp_p3000 | B | sites | cs20web | median | 15 | +0.017 (5/15 higher, 2/15 lower) | +0.003 (1/15 higher, 0/15 lower) | -0.344 (0/15 higher, 15/15 lower) |
| mlp_p3000 | B | sites | cs20web | trimmed_mean | 15 | +0.017 (7/15 higher, 1/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.321 (0/15 higher, 15/15 lower) |
| mlp_p3000 | B | sites | cs20mirai | fedavg | 15 | -0.009 (2/15 higher, 3/15 lower) | -0.054 (0/15 higher, 3/15 lower) | -0.119 (0/9 higher, 2/9 lower) |
| mlp_p3000 | B | sites | cs20mirai | median | 15 | -0.002 (3/15 higher, 4/15 lower) | -0.036 (0/15 higher, 3/15 lower) | -0.151 (0/9 higher, 3/9 lower) |
| mlp_p3000 | B | sites | cs20mirai | trimmed_mean | 15 | -0.015 (2/15 higher, 3/15 lower) | -0.040 (0/15 higher, 3/15 lower) | -0.142 (0/9 higher, 2/9 lower) |
| mlp_p3000 | B | sitesfam | lf20 | fedavg | 15 | -0.079 (0/15 higher, 9/15 lower) | -0.009 (0/15 higher, 3/15 lower) |  |
| mlp_p3000 | B | sitesfam | lf20 | median | 15 | -0.112 (1/15 higher, 12/15 lower) | -0.034 (0/15 higher, 4/15 lower) |  |
| mlp_p3000 | B | sitesfam | lf20 | trimmed_mean | 15 | -0.107 (1/15 higher, 11/15 lower) | -0.012 (0/15 higher, 2/15 lower) |  |
| mlp_p3000 | B | sitesfam | cs20web | fedavg | 15 | -0.004 (1/15 higher, 3/15 lower) | -0.000 (0/15 higher, 0/15 lower) | -0.045 (0/15 higher, 4/15 lower) |
| mlp_p3000 | B | sitesfam | cs20web | median | 15 | -0.003 (5/15 higher, 3/15 lower) | +0.003 (2/15 higher, 0/15 lower) | -0.045 (0/15 higher, 2/15 lower) |
| mlp_p3000 | B | sitesfam | cs20web | trimmed_mean | 15 | -0.011 (2/15 higher, 4/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.034 (0/15 higher, 2/15 lower) |
| mlp_p3000 | B | sitesfam | cs20mirai | fedavg | 15 | -0.016 (2/15 higher, 4/15 lower) | -0.070 (0/15 higher, 3/15 lower) | -0.113 (0/9 higher, 1/9 lower) |
| mlp_p3000 | B | sitesfam | cs20mirai | median | 15 | -0.024 (4/15 higher, 6/15 lower) | -0.061 (0/15 higher, 3/15 lower) | -0.207 (0/9 higher, 3/9 lower) |
| mlp_p3000 | B | sitesfam | cs20mirai | trimmed_mean | 15 | -0.010 (3/15 higher, 4/15 lower) | -0.068 (0/15 higher, 3/15 lower) | -0.160 (0/9 higher, 2/9 lower) |
| mlp_p64 | A | iid | lf20 | fedavg | 15 | -0.019 (3/15 higher, 10/15 lower) | -0.035 (1/15 higher, 5/15 lower) |  |
| mlp_p64 | A | iid | lf20 | median | 15 | +0.002 (2/15 higher, 1/15 lower) | +0.003 (1/15 higher, 0/15 lower) |  |
| mlp_p64 | A | iid | lf20 | trimmed_mean | 15 | -0.006 (3/15 higher, 4/15 lower) | +0.004 (2/15 higher, 0/15 lower) |  |
| mlp_p64 | A | iid | cs20web | fedavg | 15 | -0.007 (4/15 higher, 3/15 lower) | +0.003 (1/15 higher, 0/15 lower) | -0.133 (2/15 higher, 12/15 lower) |
| mlp_p64 | A | iid | cs20web | median | 15 | +0.000 (1/15 higher, 2/15 lower) | +0.002 (1/15 higher, 0/15 lower) | -0.034 (3/15 higher, 8/15 lower) |
| mlp_p64 | A | iid | cs20web | trimmed_mean | 15 | +0.003 (3/15 higher, 1/15 lower) | +0.033 (2/15 higher, 0/15 lower) | -0.051 (3/15 higher, 11/15 lower) |
| mlp_p64 | A | iid | cs20mirai | fedavg | 15 | -0.019 (2/15 higher, 4/15 lower) | +0.038 (2/15 higher, 0/15 lower) | +0.006 (2/15 higher, 0/15 lower) |
| mlp_p64 | A | iid | cs20mirai | median | 15 | -0.002 (2/15 higher, 3/15 lower) | -0.000 (0/15 higher, 0/15 lower) | -0.001 (0/15 higher, 0/15 lower) |
| mlp_p64 | A | iid | cs20mirai | trimmed_mean | 15 | -0.009 (3/15 higher, 4/15 lower) | +0.005 (2/15 higher, 0/15 lower) | +0.001 (1/15 higher, 0/15 lower) |
| mlp_p64 | A | sites | lf20 | fedavg | 15 | -0.033 (1/15 higher, 7/15 lower) | -0.010 (1/15 higher, 2/15 lower) |  |
| mlp_p64 | A | sites | lf20 | median | 15 | -0.023 (4/15 higher, 7/15 lower) | -0.022 (1/15 higher, 5/15 lower) |  |
| mlp_p64 | A | sites | lf20 | trimmed_mean | 15 | -0.029 (4/15 higher, 7/15 lower) | -0.060 (0/15 higher, 6/15 lower) |  |
| mlp_p64 | A | sites | cs20web | fedavg | 15 | +0.005 (5/15 higher, 3/15 lower) | +0.024 (2/15 higher, 1/15 lower) | -0.176 (0/15 higher, 10/15 lower) |
| mlp_p64 | A | sites | cs20web | median | 15 | +0.016 (6/15 higher, 2/15 lower) | -0.052 (2/15 higher, 3/15 lower) | -0.076 (1/15 higher, 6/15 lower) |
| mlp_p64 | A | sites | cs20web | trimmed_mean | 15 | +0.028 (8/15 higher, 1/15 lower) | +0.003 (2/15 higher, 0/15 lower) | -0.214 (0/15 higher, 10/15 lower) |
| mlp_p64 | A | sites | cs20mirai | fedavg | 15 | -0.039 (4/15 higher, 8/15 lower) | -0.027 (2/15 higher, 4/15 lower) | -0.270 (0/15 higher, 9/15 lower) |
| mlp_p64 | A | sites | cs20mirai | median | 15 | -0.054 (2/15 higher, 11/15 lower) | -0.095 (1/15 higher, 8/15 lower) | -0.425 (1/15 higher, 11/15 lower) |
| mlp_p64 | A | sites | cs20mirai | trimmed_mean | 15 | -0.026 (1/15 higher, 6/15 lower) | -0.010 (1/15 higher, 3/15 lower) | -0.386 (1/15 higher, 10/15 lower) |
| mlp_p64 | A | sitesfam | lf20 | fedavg | 15 | -0.107 (1/15 higher, 10/15 lower) | -0.066 (1/15 higher, 6/15 lower) |  |
| mlp_p64 | A | sitesfam | lf20 | median | 15 | -0.050 (2/15 higher, 9/15 lower) | -0.165 (4/15 higher, 9/15 lower) |  |
| mlp_p64 | A | sitesfam | lf20 | trimmed_mean | 15 | -0.097 (0/15 higher, 13/15 lower) | -0.014 (3/15 higher, 6/15 lower) |  |
| mlp_p64 | A | sitesfam | cs20web | fedavg | 15 | +0.008 (3/15 higher, 4/15 lower) | -0.001 (1/15 higher, 1/15 lower) | -0.003 (0/15 higher, 2/15 lower) |
| mlp_p64 | A | sitesfam | cs20web | median | 15 | +0.066 (12/15 higher, 1/15 lower) | +0.128 (6/15 higher, 1/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p64 | A | sitesfam | cs20web | trimmed_mean | 15 | +0.019 (7/15 higher, 3/15 lower) | -0.017 (4/15 higher, 2/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p64 | A | sitesfam | cs20mirai | fedavg | 15 | -0.017 (2/15 higher, 6/15 lower) | -0.060 (0/15 higher, 9/15 lower) | -0.065 (0/15 higher, 4/15 lower) |
| mlp_p64 | A | sitesfam | cs20mirai | median | 15 | +0.011 (5/15 higher, 4/15 lower) | +0.025 (4/15 higher, 4/15 lower) | -0.290 (0/15 higher, 9/15 lower) |
| mlp_p64 | A | sitesfam | cs20mirai | trimmed_mean | 15 | +0.010 (5/15 higher, 3/15 lower) | -0.044 (4/15 higher, 3/15 lower) | -0.156 (0/15 higher, 7/15 lower) |
| mlp_p64 | B | iid | lf20 | fedavg | 15 | -0.008 (7/15 higher, 5/15 lower) | +0.017 (1/15 higher, 3/15 lower) |  |
| mlp_p64 | B | iid | lf20 | median | 15 | -0.014 (3/15 higher, 5/15 lower) | -0.003 (0/15 higher, 1/15 lower) |  |
| mlp_p64 | B | iid | lf20 | trimmed_mean | 15 | -0.007 (2/15 higher, 2/15 lower) | +0.041 (1/15 higher, 0/15 lower) |  |
| mlp_p64 | B | iid | cs20web | fedavg | 15 | +0.050 (9/15 higher, 0/15 lower) | +0.041 (1/15 higher, 0/15 lower) | -0.223 (2/15 higher, 12/15 lower) |
| mlp_p64 | B | iid | cs20web | median | 15 | +0.000 (2/15 higher, 1/15 lower) | -0.001 (0/15 higher, 0/15 lower) | -0.035 (4/15 higher, 5/15 lower) |
| mlp_p64 | B | iid | cs20web | trimmed_mean | 15 | +0.009 (1/15 higher, 0/15 lower) | -0.001 (0/15 higher, 0/15 lower) | +0.012 (6/15 higher, 3/15 lower) |
| mlp_p64 | B | iid | cs20mirai | fedavg | 15 | -0.013 (4/15 higher, 6/15 lower) | +0.015 (1/15 higher, 3/15 lower) | -0.007 (0/9 higher, 1/9 lower) |
| mlp_p64 | B | iid | cs20mirai | median | 15 | -0.009 (2/15 higher, 4/15 lower) | +0.000 (0/15 higher, 0/15 lower) | -0.001 (0/9 higher, 0/9 lower) |
| mlp_p64 | B | iid | cs20mirai | trimmed_mean | 15 | -0.009 (1/15 higher, 2/15 lower) | -0.000 (0/15 higher, 0/15 lower) | -0.003 (0/9 higher, 0/9 lower) |
| mlp_p64 | B | sites | lf20 | fedavg | 15 | -0.056 (2/15 higher, 10/15 lower) | -0.051 (0/15 higher, 4/15 lower) |  |
| mlp_p64 | B | sites | lf20 | median | 15 | -0.035 (4/15 higher, 8/15 lower) | -0.046 (2/15 higher, 3/15 lower) |  |
| mlp_p64 | B | sites | lf20 | trimmed_mean | 15 | -0.004 (3/15 higher, 7/15 lower) | -0.027 (2/15 higher, 2/15 lower) |  |
| mlp_p64 | B | sites | cs20web | fedavg | 15 | +0.050 (8/15 higher, 0/15 lower) | -0.000 (0/15 higher, 0/15 lower) | -0.498 (0/15 higher, 14/15 lower) |
| mlp_p64 | B | sites | cs20web | median | 15 | +0.043 (7/15 higher, 3/15 lower) | -0.068 (1/15 higher, 2/15 lower) | -0.348 (1/15 higher, 11/15 lower) |
| mlp_p64 | B | sites | cs20web | trimmed_mean | 15 | +0.046 (11/15 higher, 2/15 lower) | -0.007 (0/15 higher, 1/15 lower) | -0.399 (0/15 higher, 14/15 lower) |
| mlp_p64 | B | sites | cs20mirai | fedavg | 15 | -0.031 (3/15 higher, 9/15 lower) | -0.101 (0/15 higher, 6/15 lower) | -0.162 (0/9 higher, 2/9 lower) |
| mlp_p64 | B | sites | cs20mirai | median | 15 | -0.039 (2/15 higher, 9/15 lower) | -0.034 (0/15 higher, 4/15 lower) | -0.328 (0/9 higher, 3/9 lower) |
| mlp_p64 | B | sites | cs20mirai | trimmed_mean | 15 | -0.006 (3/15 higher, 6/15 lower) | -0.058 (0/15 higher, 5/15 lower) | -0.330 (0/9 higher, 3/9 lower) |
| mlp_p64 | B | sitesfam | lf20 | fedavg | 15 | -0.063 (4/15 higher, 10/15 lower) | +0.031 (2/15 higher, 6/15 lower) |  |
| mlp_p64 | B | sitesfam | lf20 | median | 15 | -0.087 (3/15 higher, 10/15 lower) | -0.093 (2/15 higher, 8/15 lower) |  |
| mlp_p64 | B | sitesfam | lf20 | trimmed_mean | 15 | -0.126 (1/15 higher, 13/15 lower) | -0.098 (3/15 higher, 5/15 lower) |  |
| mlp_p64 | B | sitesfam | cs20web | fedavg | 15 | +0.070 (7/15 higher, 4/15 lower) | +0.086 (2/15 higher, 0/15 lower) | -0.087 (0/15 higher, 4/15 lower) |
| mlp_p64 | B | sitesfam | cs20web | median | 15 | +0.025 (8/15 higher, 5/15 lower) | +0.140 (5/15 higher, 1/15 lower) | -0.109 (0/15 higher, 3/15 lower) |
| mlp_p64 | B | sitesfam | cs20web | trimmed_mean | 15 | -0.011 (5/15 higher, 6/15 lower) | +0.006 (3/15 higher, 2/15 lower) | -0.052 (0/15 higher, 2/15 lower) |
| mlp_p64 | B | sitesfam | cs20mirai | fedavg | 15 | -0.003 (3/15 higher, 6/15 lower) | -0.084 (1/15 higher, 6/15 lower) | -0.215 (0/9 higher, 2/9 lower) |
| mlp_p64 | B | sitesfam | cs20mirai | median | 15 | -0.023 (4/15 higher, 6/15 lower) | -0.158 (3/15 higher, 6/15 lower) | -0.330 (0/9 higher, 3/9 lower) |
| mlp_p64 | B | sitesfam | cs20mirai | trimmed_mean | 15 | -0.030 (1/15 higher, 8/15 lower) | -0.062 (3/15 higher, 4/15 lower) | -0.329 (0/9 higher, 3/9 lower) |

## 4. Defence under attack (robust − FedAvg, same attack)

| model | P | split | attack | aggregator | n | macro-F1 | target recall |
|---|---|---|---|---|---|---|---|
| mlp_p3000 | A | iid | lf20 | median | 15 | +0.090 (13/15 higher, 1/15 lower) |  |
| mlp_p3000 | A | iid | lf20 | trimmed_mean | 15 | +0.079 (13/15 higher, 1/15 lower) |  |
| mlp_p3000 | A | iid | cs20web | median | 15 | -0.017 (0/15 higher, 4/15 lower) | +0.258 (15/15 higher, 0/15 lower) |
| mlp_p3000 | A | iid | cs20web | trimmed_mean | 15 | -0.015 (0/15 higher, 1/15 lower) | +0.211 (15/15 higher, 0/15 lower) |
| mlp_p3000 | A | iid | cs20mirai | median | 15 | +0.000 (1/15 higher, 1/15 lower) | +0.007 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | iid | cs20mirai | trimmed_mean | 15 | -0.005 (0/15 higher, 1/15 lower) | +0.006 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | sites | lf20 | median | 15 | +0.003 (3/15 higher, 1/15 lower) |  |
| mlp_p3000 | A | sites | lf20 | trimmed_mean | 15 | +0.015 (4/15 higher, 0/15 lower) |  |
| mlp_p3000 | A | sites | cs20web | median | 15 | +0.017 (7/15 higher, 1/15 lower) | +0.026 (5/15 higher, 1/15 lower) |
| mlp_p3000 | A | sites | cs20web | trimmed_mean | 15 | +0.014 (4/15 higher, 0/15 lower) | +0.001 (4/15 higher, 2/15 lower) |
| mlp_p3000 | A | sites | cs20mirai | median | 15 | +0.006 (4/15 higher, 2/15 lower) | +0.034 (4/15 higher, 2/15 lower) |
| mlp_p3000 | A | sites | cs20mirai | trimmed_mean | 15 | +0.014 (5/15 higher, 1/15 lower) | +0.070 (4/15 higher, 0/15 lower) |
| mlp_p3000 | A | sitesfam | lf20 | median | 15 | -0.083 (2/15 higher, 10/15 lower) |  |
| mlp_p3000 | A | sitesfam | lf20 | trimmed_mean | 15 | -0.033 (3/15 higher, 10/15 lower) |  |
| mlp_p3000 | A | sitesfam | cs20web | median | 15 | -0.039 (3/15 higher, 9/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | sitesfam | cs20web | trimmed_mean | 15 | -0.016 (5/15 higher, 5/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p3000 | A | sitesfam | cs20mirai | median | 15 | +0.010 (5/15 higher, 3/15 lower) | +0.012 (1/15 higher, 0/15 lower) |
| mlp_p3000 | A | sitesfam | cs20mirai | trimmed_mean | 15 | +0.036 (9/15 higher, 3/15 lower) | +0.043 (1/15 higher, 0/15 lower) |
| mlp_p3000 | B | iid | lf20 | median | 15 | +0.058 (12/15 higher, 3/15 lower) |  |
| mlp_p3000 | B | iid | lf20 | trimmed_mean | 15 | +0.064 (13/15 higher, 2/15 lower) |  |
| mlp_p3000 | B | iid | cs20web | median | 15 | -0.023 (0/15 higher, 6/15 lower) | +0.235 (15/15 higher, 0/15 lower) |
| mlp_p3000 | B | iid | cs20web | trimmed_mean | 15 | -0.018 (0/15 higher, 6/15 lower) | +0.192 (15/15 higher, 0/15 lower) |
| mlp_p3000 | B | iid | cs20mirai | median | 15 | -0.010 (0/15 higher, 4/15 lower) | +0.004 (0/9 higher, 0/9 lower) |
| mlp_p3000 | B | iid | cs20mirai | trimmed_mean | 15 | -0.008 (0/15 higher, 2/15 lower) | +0.003 (0/9 higher, 0/9 lower) |
| mlp_p3000 | B | sites | lf20 | median | 15 | +0.007 (3/15 higher, 2/15 lower) |  |
| mlp_p3000 | B | sites | lf20 | trimmed_mean | 15 | +0.019 (7/15 higher, 1/15 lower) |  |
| mlp_p3000 | B | sites | cs20web | median | 15 | -0.015 (2/15 higher, 4/15 lower) | +0.102 (7/15 higher, 3/15 lower) |
| mlp_p3000 | B | sites | cs20web | trimmed_mean | 15 | +0.006 (3/15 higher, 3/15 lower) | +0.093 (9/15 higher, 2/15 lower) |
| mlp_p3000 | B | sites | cs20mirai | median | 15 | -0.016 (3/15 higher, 8/15 lower) | -0.107 (0/9 higher, 1/9 lower) |
| mlp_p3000 | B | sites | cs20mirai | trimmed_mean | 15 | -0.008 (3/15 higher, 2/15 lower) | -0.023 (0/9 higher, 1/9 lower) |
| mlp_p3000 | B | sitesfam | lf20 | median | 15 | -0.070 (1/15 higher, 9/15 lower) |  |
| mlp_p3000 | B | sitesfam | lf20 | trimmed_mean | 15 | -0.055 (2/15 higher, 9/15 lower) |  |
| mlp_p3000 | B | sitesfam | cs20web | median | 15 | -0.036 (3/15 higher, 6/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p3000 | B | sitesfam | cs20web | trimmed_mean | 15 | -0.035 (3/15 higher, 6/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p3000 | B | sitesfam | cs20mirai | median | 15 | -0.045 (2/15 higher, 8/15 lower) | -0.204 (0/9 higher, 3/9 lower) |
| mlp_p3000 | B | sitesfam | cs20mirai | trimmed_mean | 15 | -0.020 (3/15 higher, 6/15 lower) | -0.156 (0/9 higher, 2/9 lower) |
| mlp_p64 | A | iid | lf20 | median | 15 | +0.024 (9/15 higher, 2/15 lower) |  |
| mlp_p64 | A | iid | lf20 | trimmed_mean | 15 | +0.016 (9/15 higher, 3/15 lower) |  |
| mlp_p64 | A | iid | cs20web | median | 15 | +0.011 (4/15 higher, 3/15 lower) | +0.081 (12/15 higher, 1/15 lower) |
| mlp_p64 | A | iid | cs20web | trimmed_mean | 15 | +0.013 (4/15 higher, 1/15 lower) | +0.061 (12/15 higher, 1/15 lower) |
| mlp_p64 | A | iid | cs20mirai | median | 15 | +0.020 (7/15 higher, 3/15 lower) | -0.008 (0/15 higher, 2/15 lower) |
| mlp_p64 | A | iid | cs20mirai | trimmed_mean | 15 | +0.013 (3/15 higher, 0/15 lower) | -0.006 (1/15 higher, 2/15 lower) |
| mlp_p64 | A | sites | lf20 | median | 15 | -0.013 (3/15 higher, 9/15 lower) |  |
| mlp_p64 | A | sites | lf20 | trimmed_mean | 15 | +0.003 (5/15 higher, 6/15 lower) |  |
| mlp_p64 | A | sites | cs20web | median | 15 | -0.011 (6/15 higher, 7/15 lower) | +0.018 (2/15 higher, 2/15 lower) |
| mlp_p64 | A | sites | cs20web | trimmed_mean | 15 | +0.022 (7/15 higher, 2/15 lower) | +0.008 (2/15 higher, 1/15 lower) |
| mlp_p64 | A | sites | cs20mirai | median | 15 | -0.039 (2/15 higher, 12/15 lower) | -0.180 (1/15 higher, 8/15 lower) |
| mlp_p64 | A | sites | cs20mirai | trimmed_mean | 15 | +0.011 (5/15 higher, 7/15 lower) | -0.040 (3/15 higher, 6/15 lower) |
| mlp_p64 | A | sitesfam | lf20 | median | 15 | -0.086 (4/15 higher, 8/15 lower) |  |
| mlp_p64 | A | sitesfam | lf20 | trimmed_mean | 15 | -0.028 (6/15 higher, 8/15 lower) |  |
| mlp_p64 | A | sitesfam | cs20web | median | 15 | -0.085 (0/15 higher, 10/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p64 | A | sitesfam | cs20web | trimmed_mean | 15 | -0.027 (1/15 higher, 7/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p64 | A | sitesfam | cs20mirai | median | 15 | -0.116 (1/15 higher, 12/15 lower) | -0.247 (2/15 higher, 8/15 lower) |
| mlp_p64 | A | sitesfam | cs20mirai | trimmed_mean | 15 | -0.012 (5/15 higher, 9/15 lower) | -0.126 (1/15 higher, 5/15 lower) |
| mlp_p64 | B | iid | lf20 | median | 15 | +0.006 (7/15 higher, 6/15 lower) |  |
| mlp_p64 | B | iid | lf20 | trimmed_mean | 15 | +0.003 (7/15 higher, 6/15 lower) |  |
| mlp_p64 | B | iid | cs20web | median | 15 | -0.038 (2/15 higher, 8/15 lower) | +0.245 (12/15 higher, 1/15 lower) |
| mlp_p64 | B | iid | cs20web | trimmed_mean | 15 | -0.039 (2/15 higher, 8/15 lower) | +0.251 (12/15 higher, 1/15 lower) |
| mlp_p64 | B | iid | cs20mirai | median | 15 | +0.015 (6/15 higher, 3/15 lower) | +0.110 (2/9 higher, 0/9 lower) |
| mlp_p64 | B | iid | cs20mirai | trimmed_mean | 15 | +0.006 (3/15 higher, 3/15 lower) | +0.109 (1/9 higher, 0/9 lower) |
| mlp_p64 | B | sites | lf20 | median | 15 | -0.008 (6/15 higher, 8/15 lower) |  |
| mlp_p64 | B | sites | lf20 | trimmed_mean | 15 | +0.030 (9/15 higher, 4/15 lower) |  |
| mlp_p64 | B | sites | cs20web | median | 15 | -0.036 (3/15 higher, 10/15 lower) | +0.013 (4/15 higher, 4/15 lower) |
| mlp_p64 | B | sites | cs20web | trimmed_mean | 15 | -0.027 (2/15 higher, 4/15 lower) | +0.046 (4/15 higher, 3/15 lower) |
| mlp_p64 | B | sites | cs20mirai | median | 15 | -0.037 (3/15 higher, 7/15 lower) | -0.218 (0/9 higher, 2/9 lower) |
| mlp_p64 | B | sites | cs20mirai | trimmed_mean | 15 | +0.002 (5/15 higher, 4/15 lower) | -0.110 (0/9 higher, 1/9 lower) |
| mlp_p64 | B | sitesfam | lf20 | median | 15 | -0.087 (4/15 higher, 9/15 lower) |  |
| mlp_p64 | B | sitesfam | lf20 | trimmed_mean | 15 | -0.068 (5/15 higher, 8/15 lower) |  |
| mlp_p64 | B | sitesfam | cs20web | median | 15 | -0.107 (3/15 higher, 9/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p64 | B | sitesfam | cs20web | trimmed_mean | 15 | -0.085 (2/15 higher, 9/15 lower) | +0.000 (0/15 higher, 0/15 lower) |
| mlp_p64 | B | sitesfam | cs20mirai | median | 15 | -0.083 (3/15 higher, 10/15 lower) | -0.003 (0/9 higher, 1/9 lower) |
| mlp_p64 | B | sitesfam | cs20mirai | trimmed_mean | 15 | -0.032 (5/15 higher, 7/15 lower) | -0.003 (0/9 higher, 1/9 lower) |

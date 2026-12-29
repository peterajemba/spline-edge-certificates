
### Test RMSE (standardized target, median of seeds), noise 0.0

| Task | d | mlp | kan | kan+curv | rc | rc+curv | sig | sig+curv | best |
|---|---|---|---|---|---|---|---|---|---|
| I.10.7 | 3 | 0.0120 | 0.0131 | 0.0036 | 0.0107 | 0.0043 | 0.0052 | 0.0040 | kan+curv |
| I.12.11 | 5 | 0.0210 | 0.0382 | 0.0123 | 0.0318 | 0.0169 | 0.0186 | 0.0099 | sig+curv |
| I.27.6 | 3 | 0.0127 | 0.0123 | 0.0057 | 0.0137 | 0.0113 | 0.0066 | 0.0062 | kan+curv |
| I.37.4 | 3 | 0.0099 | 0.0184 | 0.0031 | 0.0117 | 0.0069 | 0.0061 | 0.0042 | kan+curv |
| I.47.23 | 3 | 0.0132 | 0.0133 | 0.0024 | 0.0128 | 0.0068 | 0.0079 | 0.0057 | kan+curv |
| I.50.26 | 4 | 0.0379 | 0.3205 | 0.0492 | 0.0921 | 0.0423 | 0.2101 | 0.0431 | mlp |
| I.6.2 | 2 | 0.0113 | 0.0039 | 0.0019 | 0.0037 | 0.0047 | 0.0017 | 0.0030 | sig |
| I.6.2a | 1 | 0.0007 | 0.0006 | 0.0005 | 0.0004 | 0.0010 | 0.0004 | 0.0005 | rc |
| toy_4d | 4 | 0.1003 | 0.1818 | 0.0182 | 0.0113 | 0.0092 | 0.3303 | 0.0445 | rc+curv |
| toy_bessel | 1 | 0.1034 | 0.0014 | 0.0026 | 0.0010 | 0.0046 | 0.0018 | 0.0053 | rc |
| toy_expsin | 2 | 0.0235 | 0.0066 | 0.0040 | 0.0041 | 0.0055 | 0.0032 | 0.0040 | sig |
| toy_xy | 2 | 0.0057 | 0.0062 | 0.0035 | 0.0059 | 0.0055 | 0.0037 | 0.0042 | kan+curv |

Wins: mlp 1, kan 0, kan+curv 5, rc 2, rc+curv 1, sig 2, sig+curv 1
- geometric-mean RMSE ratio mlp/kan: 1.254
- geometric-mean RMSE ratio kan/kan: 1.000
- geometric-mean RMSE ratio kan+curv/kan: 0.359
- geometric-mean RMSE ratio rc/kan: 0.601
- geometric-mean RMSE ratio rc+curv/kan: 0.553
- geometric-mean RMSE ratio sig/kan: 0.612
- geometric-mean RMSE ratio sig+curv/kan: 0.472

### Test RMSE (standardized target, median of seeds), noise 0.05

| Task | d | mlp | kan | kan+curv | rc | rc+curv | sig | sig+curv | best |
|---|---|---|---|---|---|---|---|---|---|
| I.10.7 | 3 | 0.0147 | 0.0792 | 0.0120 | 0.0683 | 0.0119 | 0.0751 | 0.0147 | rc+curv |
| I.12.11 | 5 | 0.0331 | 0.1204 | 0.0280 | 0.0901 | 0.0327 | 0.1029 | 0.0308 | kan+curv |
| I.27.6 | 3 | 0.0184 | 0.0747 | 0.0156 | 0.0715 | 0.0169 | 0.0715 | 0.0164 | kan+curv |
| I.37.4 | 3 | 0.0146 | 0.0848 | 0.0160 | 0.0726 | 0.0169 | 0.0780 | 0.0174 | mlp |
| I.47.23 | 3 | 0.0174 | 0.0701 | 0.0125 | 0.0621 | 0.0124 | 0.0760 | 0.0143 | rc+curv |
| I.50.26 | 4 | 0.0506 | 0.3705 | 0.0678 | 0.1654 | 0.0617 | 0.2757 | 0.0639 | mlp |
| I.6.2 | 2 | 0.0139 | 0.0526 | 0.0112 | 0.0553 | 0.0130 | 0.0497 | 0.0126 | kan+curv |
| I.6.2a | 1 | 0.0032 | 0.0079 | 0.0033 | 0.0163 | 0.0035 | 0.0104 | 0.0038 | mlp |
| toy_4d | 4 | 0.1077 | 0.2762 | 0.0298 | 0.0715 | 0.0226 | 0.4023 | 0.0459 | rc+curv |
| toy_bessel | 1 | 0.0968 | 0.0130 | 0.0083 | 0.0168 | 0.0107 | 0.0117 | 0.0100 | kan+curv |
| toy_expsin | 2 | 0.0261 | 0.0492 | 0.0156 | 0.0572 | 0.0123 | 0.0482 | 0.0190 | rc+curv |
| toy_xy | 2 | 0.0094 | 0.0391 | 0.0107 | 0.0454 | 0.0138 | 0.0407 | 0.0158 | mlp |

Wins: mlp 4, kan 0, kan+curv 4, rc 0, rc+curv 4, sig 0, sig+curv 0
- geometric-mean RMSE ratio mlp/kan: 0.346
- geometric-mean RMSE ratio kan/kan: 1.000
- geometric-mean RMSE ratio kan+curv/kan: 0.231
- geometric-mean RMSE ratio rc/kan: 0.876
- geometric-mean RMSE ratio rc+curv/kan: 0.240
- geometric-mean RMSE ratio sig/kan: 0.996
- geometric-mean RMSE ratio sig+curv/kan: 0.273

### Hidden values outside the grid (share of test-set hidden values, mean over tasks and seeds)

- kan, noise 0.0: mean 1.256%, max 7.525% over 36 runs
- kan, noise 0.05: mean 1.631%, max 7.391% over 36 runs
- kan+curv, noise 0.0: mean 1.991%, max 9.856% over 36 runs
- kan+curv, noise 0.05: mean 2.486%, max 10.550% over 36 runs
- rc, noise 0.0: mean 0.000%, max 0.000% over 36 runs
- rc, noise 0.05: mean 0.000%, max 0.000% over 36 runs
- rc+curv, noise 0.0: mean 0.000%, max 0.003% over 36 runs
- rc+curv, noise 0.05: mean 0.003%, max 0.094% over 36 runs
- sig, noise 0.0: mean 0.000%, max 0.000% over 36 runs
- sig, noise 0.05: mean 0.000%, max 0.000% over 36 runs
- sig+curv, noise 0.0: mean 0.000%, max 0.000% over 36 runs
- sig+curv, noise 0.05: mean 0.000%, max 0.000% over 36 runs

### Certified bound / measured value (range-closed runs; bound must be >= measured)

| Variant | q | runs | violations | median ratio | min ratio | max ratio |
|---|---|---|---|---|---|---|
| rc | 1 | 72 | 0 | 91.8 | 21.64 | 254.0 |
| rc | 2 | 72 | 0 | 1636.0 | 131.57 | 10425.8 |
| rc | 3 | 66 | 0 | 10996.4 | 491.02 | 80798.9 |
| rc+curv | 1 | 72 | 0 | 4.0 | 1.15 | 12.3 |
| rc+curv | 2 | 72 | 0 | 15.0 | 2.21 | 72.7 |
| rc+curv | 3 | 66 | 0 | 33.3 | 1.95 | 484.9 |
| sig | 1 | 72 | 0 | 1948.2 | 78.24 | 47894.3 |
| sig | 2 | 72 | 0 | 139420.9 | 2996.22 | 4240219.7 |
| sig | 3 | 66 | 0 | 2974962.1 | 57028.60 | 494625582.1 |
| sig+curv | 1 | 72 | 0 | 17.0 | 6.29 | 49.0 |
| sig+curv | 2 | 72 | 0 | 171.3 | 31.26 | 940.5 |
| sig+curv | 3 | 66 | 0 | 1165.0 | 85.60 | 19019.0 |

### Measured network curvature M2 (median over tasks of the median over seeds), noise 0.05

- mlp: 18.8
- kan: 781.0
- kan+curv: 64.1
- rc: 681.2
- rc+curv: 29.0
- sig: 851.4
- sig+curv: 28.1

### Parameter counts (example task with d = 3)

- mlp: 4481
- kan: 1440
- kan+curv: 1440
- rc: 1346
- rc+curv: 1346
- sig: 1248
- sig+curv: 1248

### Grid sweep (median over seeds)

| Task | penalty | G | test RMSE (clean) | gap (test - train MSE) | bound M1 | bound M2 | measured M2 | Zhang-Zhou measure | earlier variant |
|---|---|---|---|---|---|---|---|---|---|
| rc I.6.2 | none | 5 | 0.0167 | 0.00058 | 202.5 | 11088 | 50.0 | 2974 | 3361 |
| rc I.6.2 | none | 10 | 0.0531 | 0.00427 | 2000.2 | 1103259 | 627.4 | 26467 | 29952 |
| rc I.6.2 | none | 20 | 0.1271 | 0.01861 | 11609.8 | 47150325 | 5684.4 | 155159 | 201397 |
| rc I.6.2 | none | 40 | 0.2113 | 0.04713 | 54132.0 | 980096542 | 56142.9 | 822729 | 1183372 |
| rc I.6.2 | curv | 5 | 0.0112 | 0.00017 | 31.8 | 580 | 34.5 | 1049 | 843 |
| rc I.6.2 | curv | 10 | 0.0124 | 0.00029 | 28.9 | 451 | 33.5 | 1841 | 1484 |
| rc I.6.2 | curv | 20 | 0.0135 | 0.00039 | 25.3 | 427 | 39.9 | 4147 | 2913 |
| rc I.6.2 | curv | 40 | 0.0157 | 0.00047 | 27.4 | 508 | 40.4 | 5605 | 4537 |
| rc toy_expsin | none | 5 | 0.0207 | 0.00077 | 240.5 | 17746 | 174.3 | 3637 | 3913 |
| rc toy_expsin | none | 10 | 0.0556 | 0.00455 | 1959.5 | 1419862 | 988.4 | 24441 | 30634 |
| rc toy_expsin | none | 20 | 0.1229 | 0.01757 | 10484.2 | 39754217 | 9142.2 | 135380 | 199776 |
| rc toy_expsin | none | 40 | 0.1721 | 0.03213 | 44062.8 | 931106668 | 100989.8 | 725749 | 1181598 |
| rc toy_expsin | curv | 5 | 0.0125 | 0.00018 | 59.1 | 1381 | 75.9 | 1501 | 1210 |
| rc toy_expsin | curv | 10 | 0.0135 | 0.00026 | 43.5 | 930 | 95.5 | 2363 | 2112 |
| rc toy_expsin | curv | 20 | 0.0143 | 0.00047 | 43.2 | 1243 | 118.0 | 4680 | 3981 |
| rc toy_expsin | curv | 40 | 0.0157 | 0.00052 | 43.6 | 1312 | 117.5 | 8600 | 6337 |
| sig I.6.2 | none | 5 | 0.0172 | 0.00048 | 2275.3 | 1108554 | 69.4 | nan | nan |
| sig I.6.2 | none | 10 | 0.0480 | 0.00353 | 67370.4 | 361813178 | 809.0 | nan | nan |
| sig I.6.2 | none | 20 | 0.1386 | 0.02163 | 279326.2 | 5523336685 | 5569.2 | nan | nan |
| sig I.6.2 | none | 40 | 0.1350 | 0.02073 | 76198.3 | 2097691695 | 33565.2 | nan | nan |
| sig I.6.2 | curv | 5 | 0.0116 | 0.00025 | 120.1 | 4018 | 33.1 | nan | nan |
| sig I.6.2 | curv | 10 | 0.0168 | 0.00057 | 230.7 | 22041 | 100.5 | nan | nan |
| sig I.6.2 | curv | 20 | 0.0173 | 0.00067 | 139.4 | 10776 | 68.6 | nan | nan |
| sig I.6.2 | curv | 40 | 0.0178 | 0.00083 | 100.6 | 6244 | 57.4 | nan | nan |
| sig toy_expsin | none | 5 | 0.0200 | 0.00075 | 3751.6 | 2377497 | 119.7 | nan | nan |
| sig toy_expsin | none | 10 | 0.0552 | 0.00426 | 73367.9 | 441921197 | 715.1 | nan | nan |
| sig toy_expsin | none | 20 | 0.1368 | 0.02112 | 178402.2 | 2221696024 | 10665.3 | nan | nan |
| sig toy_expsin | none | 40 | 0.2087 | 0.04607 | 84917.3 | 1957240116 | 42046.1 | nan | nan |
| sig toy_expsin | curv | 5 | 0.0153 | 0.00041 | 216.9 | 10206 | 80.5 | nan | nan |
| sig toy_expsin | curv | 10 | 0.0192 | 0.00066 | 305.6 | 22971 | 107.6 | nan | nan |
| sig toy_expsin | curv | 20 | 0.0203 | 0.00085 | 310.5 | 29315 | 106.1 | nan | nan |
| sig toy_expsin | curv | 40 | 0.0217 | 0.00100 | 250.4 | 25354 | 125.6 | nan | nan |

### Frustum family (mean over seeds; lengths in units of the frustum's base semi-axis)

| Model | params | test RMSE | hole RMSE | twist error (deg, mean / max) | bend error (mean / max) |
|---|---|---|---|---|---|
| ssn | 11520 | 0.0237 | 0.0029 | 1.78 / 4.42 | 0.0174 / 0.0440 |
| ssn+curv | 11520 | 0.0043 | 0.0042 | 0.28 / 0.71 | 0.0045 / 0.0082 |
| rc_flat | 5382 | 0.0181 | 0.0029 | 2.19 / 4.32 | 0.0201 / 0.0390 |
| rc_flat+curv | 5382 | 0.0071 | 0.0056 | 0.89 / 2.01 | 0.0036 / 0.0071 |
| kan | 5760 | 0.2037 | 0.0049 | 15.89 / 39.01 | 0.1349 / 0.2804 |
| kan+curv | 5760 | 0.0027 | 0.0020 | 0.21 / 0.61 | 0.0020 / 0.0042 |
| sig | 4992 | 0.0206 | 0.0023 | 0.87 / 2.63 | 0.0138 / 0.0358 |
| sig+curv | 4992 | 0.0035 | 0.0035 | 0.29 / 0.70 | 0.0017 / 0.0054 |
| mlp | 17667 | 0.0138 | 0.0155 | 0.67 / 1.57 | 0.0029 / 0.0070 |
| mlp+wd1e-4 | 17667 | 0.0138 | 0.0155 | 0.67 / 1.56 | 0.0029 / 0.0070 |
| mlp+wd1e-3 | 17667 | 0.0139 | 0.0156 | 0.67 / 1.56 | 0.0029 / 0.0070 |

### ssn certificates on the 16 test codes (all seeds)

- n seeds: 2, M1 median 46.42, M2 median 1526.3
- centroid slope: measured max 1.068, certificate (2 M1) median 92.85; violations 0
- centroid curvature: measured max 10.210, certificate (4 M2) median 6105.2; violations 0
- twist rate: measured max 1.289 rad per unit s, certificate min over s median 1869.49; violations 0 (checked against the smallest certificate along s, a stricter test than pointwise)
- dominant-point twist error vs truth: mean 1.74 deg; bend error mean 0.0174

### ssn+curv certificates on the 16 test codes (all seeds)

- n seeds: 2, M1 median 6.65, M2 median 18.0
- centroid slope: measured max 0.939, certificate (2 M1) median 13.30; violations 0
- centroid curvature: measured max 1.452, certificate (4 M2) median 72.2; violations 0
- twist rate: measured max 0.996 rad per unit s, certificate min over s median 267.48; violations 0 (checked against the smallest certificate along s, a stricter test than pointwise)
- dominant-point twist error vs truth: mean 0.29 deg; bend error mean 0.0045
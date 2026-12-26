# E3: public regression data, 5 seeds, two hidden layers of width 8

## Test RMSE in the target's units, mean +- sd over seeds (params)

| Data set | rc+curv | sw-id | sw | kan+curv | mlp |
|---|---|---|---|---|---|
| airfoil (dB) | 1.595 +- 0.19 (1570) | 1.454 +- 0.13 (1568) | 1.465 +- 0.11 (1568) | 1.495 +- 0.23 (1680) | 1.803 +- 0.28 (4609) |
| concrete (MPa) | 5.273 +- 0.41 (1906) | 5.117 +- 0.17 (1904) | 5.241 +- 0.22 (1904) | 5.463 +- 0.37 (2040) | 6.383 +- 1.4 (4801) |
| california (USD) | 5.466e+04 +- 1.3e+03 (1906) | 5.495e+04 +- 1.7e+03 (1904) | 5.36e+04 +- 1.4e+03 (1904) | 5.564e+04 +- 1.5e+03 (2040) | 5.786e+04 +- 2.3e+03 (4801) |

## Certificates: median over seeds of certified / measured, and theirs / ours (per seed, then median)

| Data set | q | ours layer-wise | ours sign-tracking | theirs layer-wise | theirs sign-tracking | theirs/ours best | ours tighter |
|---|---|---|---|---|---|---|---|
| airfoil | M1 | 16.78 | 9.15 | 24.60 | 8.02 | 1.01 | 3 of 5 |
|  |  | measured ours 26.1 | | measured theirs 28.8 | | | |
| airfoil | M2 | 100.78 | 32.83 | 168.72 | 29.06 | 1.58 | 3 of 5 |
|  |  | measured ours 416 | | measured theirs 446 | | | |
| concrete | M1 | 6.74 | 4.54 | 16.76 | 6.32 | 1.20 | 4 of 5 |
|  |  | measured ours 17.5 | | measured theirs 15.4 | | | |
| concrete | M2 | 22.04 | 10.23 | 119.67 | 23.61 | 1.81 | 5 of 5 |
|  |  | measured ours 157 | | measured theirs 133 | | | |
| california | M1 | 5.29 | 3.26 | 11.00 | 3.61 | 1.08 | 4 of 5 |
|  |  | measured ours 56.3 | | measured theirs 56.6 | | | |
| california | M2 | 23.56 | 7.90 | 55.92 | 9.14 | 1.35 | 4 of 5 |
|  |  | measured ours 1.48e+03 | | measured theirs 1.32e+03 | | | |

Sign-tracking certificate below a measured value: 0 cases

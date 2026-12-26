# E8 MNIST certified robustness

eps in [-1,1] units (pixel units = eps/2). Cells: test certified accuracy, mean (sd) over seeds; per-radius validation pick.

| Model | params | seeds | cert 0.05 | cert 0.1 | cert 0.2 | cert 0.4 | cert 0.6 |
|---|---|---|---|---|---|---|---|
| rc-ibp | 181460 | 3 | 0.925 (0.002) | 0.894 (0.001) | 0.828 (0.003) | 0.674 (0.012) | 0.008 (0.003) |
| mlp-ibp | 55050 | 3 | 0.902 (0.002) | 0.831 (0.007) | 0.683 (0.012) | 0.391 (0.022) | 0.134 (0.034) |
| mlp-lip | 55050 | 3 | 0.841 (0.007) | 0.737 (0.011) | 0.545 (0.036) | 0.245 (0.018) | 0.049 (0.006) |
| mlp-ibp-wide | 199210 | 3 | 0.929 (0.002) | 0.872 (0.006) | 0.743 (0.011) | 0.443 (0.016) | 0.147 (0.030) |
| mlp-lip-wide | 199210 | 3 | 0.879 (0.002) | 0.802 (0.005) | 0.645 (0.008) | 0.355 (0.021) | 0.115 (0.007) |

| Model | eps | picked hyper per seed | clean | PGD |
|---|---|---|---|---|
| rc-ibp | 0.05 | [0.1, 0.1, 0.1] | 0.947 | 0.938 |
| rc-ibp | 0.1 | [0.1, 0.1, 0.1] | 0.947 | 0.928 |
| rc-ibp | 0.2 | [0.2, 0.2, 0.2] | 0.930 | 0.888 |
| rc-ibp | 0.4 | [0.4, 0.4, 0.4] | 0.882 | 0.814 |
| rc-ibp | 0.6 | [0.6, 0.6, 0.6] | 0.485 | 0.230 |
| mlp-ibp | 0.05 | [0.1, 0.1, 0.1] | 0.944 | 0.913 |
| mlp-ibp | 0.1 | [0.1, 0.2, 0.2] | 0.924 | 0.855 |
| mlp-ibp | 0.2 | [0.2, 0.4, 0.2] | 0.892 | 0.730 |
| mlp-ibp | 0.4 | [0.4, 0.6, 0.4] | 0.811 | 0.469 |
| mlp-ibp | 0.6 | [0.6, 0.6, 0.6] | 0.778 | 0.221 |
| mlp-lip | 0.05 | [8.0, 8.0, 8.0] | 0.909 | 0.876 |
| mlp-lip | 0.1 | [8.0, 8.0, 8.0] | 0.909 | 0.832 |
| mlp-lip | 0.2 | [2.0, 2.0, 2.0] | 0.790 | 0.645 |
| mlp-lip | 0.4 | [2.0, 2.0, 1.0] | 0.766 | 0.456 |
| mlp-lip | 0.6 | [1.0, 0.5, 1.0] | 0.697 | 0.256 |
| mlp-ibp-wide | 0.05 | [0.1, 0.1, 0.1] | 0.964 | 0.940 |
| mlp-ibp-wide | 0.1 | [0.1, 0.2, 0.1] | 0.957 | 0.901 |
| mlp-ibp-wide | 0.2 | [0.2, 0.2, 0.2] | 0.940 | 0.802 |
| mlp-ibp-wide | 0.4 | [0.4, 0.4, 0.6] | 0.849 | 0.523 |
| mlp-ibp-wide | 0.6 | [0.6, 0.6, 0.6] | 0.821 | 0.245 |
| mlp-lip-wide | 0.05 | [8.0, 8.0, 8.0] | 0.930 | 0.904 |
| mlp-lip-wide | 0.1 | [8.0, 8.0, 8.0] | 0.930 | 0.870 |
| mlp-lip-wide | 0.2 | [2.0, 2.0, 2.0] | 0.820 | 0.709 |
| mlp-lip-wide | 0.4 | [2.0, 2.0, 2.0] | 0.820 | 0.542 |
| mlp-lip-wide | 0.6 | [0.5, 0.5, 0.5] | 0.671 | 0.283 |

Runs: 78. Certified points broken by PGD: 0. Max gradient/bound (500 test pts): 0.9999.
Best clean test accuracy over settings: rc-ibp 0.950, mlp-ibp 0.946, mlp-lip 0.970, mlp-ibp-wide 0.965, mlp-lip-wide 0.980

## Checks

Interval-bound soundness (check_mnist_bounds.py): two briefly trained range-closed networks, 200 test images, 200 sampled points per eps-ball (half at corners), 5 radii: smallest gap between sampled margin and its lower bound = 0.0060 (no violation if >= 0).

Attack strength (attack_check_mnist.py): range-closed network retrained at train eps 0.2 (input units), seed 0, first 1,000 test images.

| eps | clean | PGD-20 CE | PGD-200 margin x5 | PGD-200 margin big step | transfer from IBP wide MLP | all attacks | certified (interval only) | certified but broken |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 0.909 | 0.865 | 0.862 | 0.863 | 0.890 | 0.862 | 0.798 | 0 |
| 0.4 | 0.909 | 0.797 | 0.794 | 0.804 | 0.848 | 0.790 | 0.001 | 0 |
| 0.6 | 0.909 | 0.671 | 0.647 | 0.700 | 0.732 | 0.616 | 0.000 | 0 |

## Radius 0.3 runs (run_mnist_r03.sh, files *_r03.json)
Train radii 0.6 and 0.8 in input units (0.3 and 0.4 pixel units) for interval-trained families, scales 0.5 and 1 for 1-Lipschitz ones; they are candidates in the picks above. The range-closed 0.8 setting was lost when the machine restarted and was not rerun, since the 0.6 setting already failed to train.

| Model | train hyper | runs | clean | cert 0.6 | PGD 0.6 |
|---|---|---|---|---|---|
| rc-ibp | 0.6 | 3 | 0.485 | 0.008 | 0.230 |
| mlp-ibp | 0.6 | 3 | 0.778 | 0.134 | 0.221 |
| mlp-ibp | 0.8 | 3 | 0.758 | 0.076 | 0.151 |
| mlp-lip | 0.5 | 3 | 0.642 | 0.036 | 0.249 |
| mlp-lip | 1.0 | 3 | 0.719 | 0.046 | 0.248 |
| mlp-ibp-wide | 0.6 | 3 | 0.821 | 0.147 | 0.245 |
| mlp-ibp-wide | 0.8 | 3 | 0.788 | 0.086 | 0.180 |
| mlp-lip-wide | 0.5 | 3 | 0.671 | 0.115 | 0.283 |
| mlp-lip-wide | 1.0 | 3 | 0.761 | 0.092 | 0.296 |

Published, for comparison (convolutional networks, long training): Gowal et al., ICCV 2019, Table 4, IBP verified error 8.05% at 0.3 pixel (clean error 1.66%); Zhang et al., ICLR 2020 (CROWN-IBP), 7.02% verified error at 0.3.

## Slower-schedule retry at radius 0.3 (E8d, run_mnist_r03_slow.sh and run_mnist_r03_slow_mlp.sh, seed 0)
18,000 steps; clean loss for the first 10%, radius ramped from 10% to 70%; train radius 0.6 (input units).

| Model | clean | cert 0.025 | cert 0.05 | cert 0.1 | cert 0.2 | cert 0.3 | PGD 0.3 | train secs |
|---|---|---|---|---|---|---|---|---|
| mlp-ibp-wide | 0.849 | 0.824 | 0.794 | 0.721 | 0.523 | 0.286 | 0.426 | 57 |
| rc-ibp | 0.621 | 0.507 | 0.458 | 0.378 | 0.213 | 0.066 | 0.224 | 1867 |

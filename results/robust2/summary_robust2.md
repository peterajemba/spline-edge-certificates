### breast_cancer (3 seeds; hyperparameter picked per radius on validation)

| Model | eps 0.025: certified / clean / PGD | eps 0.05: certified / clean / PGD | eps 0.1: certified / clean / PGD | eps 0.2: certified / clean / PGD |
|---|---|---|---|---|
| rc-ibp | 0.938 / 0.964 / 0.941 | 0.928 / 0.959 / 0.935 | 0.879 / 0.956 / 0.884 | 0.755 / 0.938 / 0.757 |
| rc+cert | 0.941 / 0.961 / 0.941 | 0.928 / 0.966 / 0.930 | 0.860 / 0.959 / 0.863 | 0.747 / 0.933 / 0.755 |
| sig+cert | 0.938 / 0.964 / 0.938 | 0.928 / 0.961 / 0.928 | 0.840 / 0.964 / 0.850 | 0.672 / 0.907 / 0.703 |
| mlp+cert | 0.930 / 0.953 / 0.941 | 0.902 / 0.951 / 0.915 | 0.783 / 0.943 / 0.837 | 0.620 / 0.620 / 0.620 |
| mlp-ibp | 0.928 / 0.946 / 0.933 | 0.907 / 0.948 / 0.915 | 0.837 / 0.941 / 0.848 | 0.749 / 0.933 / 0.767 |
| mlp-lip | 0.938 / 0.953 / 0.938 | 0.928 / 0.953 / 0.928 | 0.873 / 0.953 / 0.873 | 0.767 / 0.928 / 0.767 |

Best clean accuracy (picked on validation clean accuracy):
- rc-ibp: 0.964
- rc+cert: 0.961
- sig+cert: 0.961
- mlp+cert: 0.961
- mlp-ibp: 0.966
- mlp-lip: 0.959

- certified points broken by PGD (every run, every radius): 0
- largest measured gradient / certified bound at a test point: 1.0000 over 93 runs

### digits (3 seeds; hyperparameter picked per radius on validation)

| Model | eps 0.025: certified / clean / PGD | eps 0.05: certified / clean / PGD | eps 0.1: certified / clean / PGD | eps 0.2: certified / clean / PGD |
|---|---|---|---|---|
| rc-ibp | 0.950 / 0.959 / 0.954 | 0.942 / 0.958 / 0.948 | 0.901 / 0.958 / 0.928 | 0.763 / 0.958 / 0.863 |
| rc+cert | 0.934 / 0.970 / 0.957 | 0.887 / 0.964 / 0.929 | 0.728 / 0.961 / 0.868 | 0.145 / 0.923 / 0.647 |
| sig+cert | 0.882 / 0.968 / 0.956 | 0.698 / 0.956 / 0.924 | 0.214 / 0.887 / 0.793 | 0.000 / 0.913 / 0.539 |
| mlp+cert | 0.797 / 0.970 / 0.959 | 0.392 / 0.964 / 0.926 | 0.054 / 0.417 / 0.370 | 0.041 / 0.690 / 0.367 |
| mlp-ibp | 0.966 / 0.975 / 0.969 | 0.946 / 0.974 / 0.957 | 0.922 / 0.973 / 0.935 | 0.758 / 0.973 / 0.845 |
| mlp-lip | 0.956 / 0.970 / 0.961 | 0.931 / 0.970 / 0.942 | 0.865 / 0.966 / 0.897 | 0.715 / 0.932 / 0.774 |

Best clean accuracy (picked on validation clean accuracy):
- rc-ibp: 0.966
- rc+cert: 0.967
- sig+cert: 0.977
- mlp+cert: 0.977
- mlp-ibp: 0.977
- mlp-lip: 0.975

- certified points broken by PGD (every run, every radius): 0
- largest measured gradient / certified bound at a test point: 0.9999 over 93 runs


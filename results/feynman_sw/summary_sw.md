# E2c: sigmoid-wrapped KAN in Southworth et al.'s setup (12 tasks)


## Test RMSE, median of seeds, noise 0.0

| Task | kan | kan+curv | rc | rc+curv | sig | sig+curv | sw+curv | sw-id+curv | sw-id-d2+curv | rc-d3+curv |
|---|---|---|---|---|---|---|---|---|---|---|
| I.10.7 | 0.0131 | 0.0036 | 0.0107 | 0.0043 | 0.0052 | 0.0040 | 0.0109 | 0.0034 | 0.0028 | 0.0048 |
| I.12.11 | 0.0382 | 0.0123 | 0.0318 | 0.0169 | 0.0186 | 0.0099 | 0.0167 | 0.0068 | 0.0081 | 0.0148 |
| I.27.6 | 0.0123 | 0.0057 | 0.0137 | 0.0113 | 0.0066 | 0.0062 | 0.0136 | 0.0043 | 0.0060 | 0.0096 |
| I.37.4 | 0.0184 | 0.0031 | 0.0117 | 0.0069 | 0.0061 | 0.0042 | 0.0212 | 0.0031 | 0.0023 | 0.0060 |
| I.47.23 | 0.0133 | 0.0024 | 0.0128 | 0.0068 | 0.0079 | 0.0057 | 0.0128 | 0.0023 | 0.0024 | 0.0072 |
| I.50.26 | 0.3205 | 0.0492 | 0.0921 | 0.0423 | 0.2101 | 0.0431 | 0.0503 | 0.0307 | 0.0348 | 0.0297 |
| I.6.2 | 0.0039 | 0.0019 | 0.0037 | 0.0047 | 0.0017 | 0.0030 | 0.0115 | 0.0015 | 0.0018 | 0.0048 |
| I.6.2a | 0.0006 | 0.0005 | 0.0004 | 0.0010 | 0.0004 | 0.0005 | 0.0074 | 0.0004 | 0.0003 | 0.0014 |
| toy_4d | 0.1818 | 0.0182 | 0.0113 | 0.0092 | 0.3303 | 0.0445 | 0.0448 | 0.0105 | 0.0125 | 0.0103 |
| toy_bessel | 0.0014 | 0.0026 | 0.0010 | 0.0046 | 0.0018 | 0.0053 | 0.0364 | 0.0030 | 0.0034 | 0.0055 |
| toy_expsin | 0.0066 | 0.0040 | 0.0041 | 0.0055 | 0.0032 | 0.0040 | 0.0206 | 0.0027 | 0.0026 | 0.0055 |
| toy_xy | 0.0062 | 0.0035 | 0.0059 | 0.0055 | 0.0037 | 0.0042 | 0.0149 | 0.0028 | 0.0020 | 0.0069 |
- geometric-mean ratio kan/kan: 1.000 over 12 tasks
- geometric-mean ratio kan+curv/kan: 0.359 over 12 tasks
- geometric-mean ratio rc/kan: 0.601 over 12 tasks
- geometric-mean ratio rc+curv/kan: 0.553 over 12 tasks
- geometric-mean ratio sig/kan: 0.612 over 12 tasks
- geometric-mean ratio sig+curv/kan: 0.472 over 12 tasks
- geometric-mean ratio sw+curv/kan: 1.492 over 12 tasks
- geometric-mean ratio sw-id+curv/kan: 0.285 over 12 tasks
- geometric-mean ratio sw-id-d2+curv/kan: 0.285 over 12 tasks
- geometric-mean ratio rc-d3+curv/kan: 0.563 over 12 tasks
- geometric-mean ratio sw+curv/rc+curv: 2.699; sw better on 1 of 12 tasks
- geometric-mean ratio sw+curv/sig+curv: 3.164; sw+curv better on 0 of 12
- geometric-mean ratio sw+curv/rc+curv: 2.699; sw+curv better on 1 of 12
- geometric-mean ratio sw-id+curv/sig+curv: 0.605; sw-id+curv better on 12 of 12
- geometric-mean ratio sw-id+curv/rc+curv: 0.516; sw-id+curv better on 11 of 12
- geometric-mean ratio sw-id+curv/rc-d3+curv: 0.506; sw-id+curv better on 10 of 12
- geometric-mean ratio sw-id-d2+curv/rc+curv: 0.515; sw-id-d2+curv better on 11 of 12
- geometric-mean ratio rc-d3+curv/rc+curv: 1.019; rc-d3+curv better on 4 of 12

## Test RMSE, median of seeds, noise 0.05

| Task | kan | kan+curv | rc | rc+curv | sig | sig+curv | sw+curv | sw-id+curv | sw-id-d2+curv | rc-d3+curv |
|---|---|---|---|---|---|---|---|---|---|---|
| I.10.7 | 0.0792 | 0.0120 | 0.0683 | 0.0119 | 0.0751 | 0.0147 | 0.0178 | 0.0126 | 0.0134 | 0.0120 |
| I.12.11 | 0.1204 | 0.0280 | 0.0901 | 0.0327 | 0.1029 | 0.0308 | 0.0292 | 0.0246 | 0.0271 | 0.0277 |
| I.27.6 | 0.0747 | 0.0156 | 0.0715 | 0.0169 | 0.0715 | 0.0164 | 0.0193 | 0.0143 | 0.0154 | 0.0160 |
| I.37.4 | 0.0848 | 0.0160 | 0.0726 | 0.0169 | 0.0780 | 0.0174 | 0.0242 | 0.0131 | 0.0136 | 0.0174 |
| I.47.23 | 0.0701 | 0.0125 | 0.0621 | 0.0124 | 0.0760 | 0.0143 | 0.0176 | 0.0119 | 0.0124 | 0.0137 |
| I.50.26 | 0.3705 | 0.0678 | 0.1654 | 0.0617 | 0.2757 | 0.0639 | 0.0713 | 0.0533 | 0.0612 | 0.0395 |
| I.6.2 | 0.0526 | 0.0112 | 0.0553 | 0.0130 | 0.0497 | 0.0126 | 0.0173 | 0.0119 | 0.0124 | 0.0121 |
| I.6.2a | 0.0079 | 0.0033 | 0.0163 | 0.0035 | 0.0104 | 0.0038 | 0.0095 | 0.0051 | 0.0045 | 0.0037 |
| toy_4d | 0.2762 | 0.0298 | 0.0715 | 0.0226 | 0.4023 | 0.0459 | 0.0505 | 0.0324 | 0.0351 | 0.0213 |
| toy_bessel | 0.0130 | 0.0083 | 0.0168 | 0.0107 | 0.0117 | 0.0100 | 0.0403 | 0.0111 | 0.0094 | 0.0100 |
| toy_expsin | 0.0492 | 0.0156 | 0.0572 | 0.0123 | 0.0482 | 0.0190 | 0.0274 | 0.0114 | 0.0136 | 0.0127 |
| toy_xy | 0.0391 | 0.0107 | 0.0454 | 0.0138 | 0.0407 | 0.0158 | 0.0210 | 0.0136 | 0.0133 | 0.0147 |
- geometric-mean ratio kan/kan: 1.000 over 12 tasks
- geometric-mean ratio kan+curv/kan: 0.231 over 12 tasks
- geometric-mean ratio rc/kan: 0.876 over 12 tasks
- geometric-mean ratio rc+curv/kan: 0.240 over 12 tasks
- geometric-mean ratio sig/kan: 0.996 over 12 tasks
- geometric-mean ratio sig+curv/kan: 0.273 over 12 tasks
- geometric-mean ratio sw+curv/kan: 0.392 over 12 tasks
- geometric-mean ratio sw-id+curv/kan: 0.234 over 12 tasks
- geometric-mean ratio sw-id-d2+curv/kan: 0.243 over 12 tasks
- geometric-mean ratio rc-d3+curv/kan: 0.228 over 12 tasks
- geometric-mean ratio sw+curv/rc+curv: 1.635; sw better on 1 of 12 tasks
- geometric-mean ratio sw+curv/sig+curv: 1.434; sw+curv better on 1 of 12
- geometric-mean ratio sw+curv/rc+curv: 1.635; sw+curv better on 1 of 12
- geometric-mean ratio sw-id+curv/sig+curv: 0.858; sw-id+curv better on 10 of 12
- geometric-mean ratio sw-id+curv/rc+curv: 0.978; sw-id+curv better on 8 of 12
- geometric-mean ratio sw-id+curv/rc-d3+curv: 1.028; sw-id+curv better on 7 of 12
- geometric-mean ratio sw-id-d2+curv/rc+curv: 1.015; sw-id-d2+curv better on 8 of 12
- geometric-mean ratio rc-d3+curv/rc+curv: 0.952; rc-d3+curv better on 6 of 12

## Certified bound / measured value (bound must be >= measured)

| Variant | q | runs | violations | median ratio | min ratio | max ratio |
|---|---|---|---|---|---|---|
| rc+curv | 1 | 72 | 0 | 4.0 | 1.15 | 12.3 |
| rc+curv | 2 | 72 | 0 | 15.0 | 2.21 | 72.7 |
| rc-d3+curv | 1 | 72 | 0 | 6.2 | 1.14 | 21.1 |
| rc-d3+curv | 2 | 72 | 0 | 45.4 | 3.54 | 309.9 |
| sig+curv | 1 | 72 | 0 | 17.0 | 6.29 | 49.0 |
| sig+curv | 2 | 72 | 0 | 171.3 | 31.26 | 940.5 |
| sw+curv | 1 | 72 | 0 | 46.9 | 9.84 | 466.7 |
| sw+curv | 2 | 72 | 0 | 1137.4 | 65.67 | 60818.9 |
| sw-id+curv | 1 | 72 | 0 | 48.5 | 9.91 | 1039.9 |
| sw-id+curv | 2 | 72 | 0 | 1607.0 | 92.30 | 428614.7 |
| sw-id-d2+curv | 1 | 72 | 0 | 14.6 | 4.28 | 75.4 |
| sw-id-d2+curv | 2 | 72 | 0 | 116.4 | 14.81 | 4169.9 |

## Certified bound values, median over tasks of the median over seeds, noise 0.05

- M1: rc+curv 38.2, rc-d3+curv 58.2, sig+curv 115, sw+curv 344, sw-id+curv 300, sw-id-d2+curv 97.2; sw/rc 9.0
  per-task sw/rc ratio: median 8.8, range 3.2 to 450.7
- M2: rc+curv 673, rc-d3+curv 1.92e+03, sig+curv 2.05e+03, sw+curv 3.27e+04, sw-id+curv 1.48e+04, sw-id-d2+curv 2.7e+03; sw/rc 48.6
  per-task sw/rc ratio: median 43.6, range 6.6 to 273799.4

## Other

- hidden values outside the grid, sw+curv, noise 0.0: max 0.000% over 36 runs
- hidden values outside the grid, sw+curv, noise 0.05: max 0.000% over 36 runs
- picked lambda counts: 1e-05: 26, 3e-05: 8, 0.0001: 16, 0.0003: 14, 0.001: 8
- epochs used: median 206, min 122, max 300 (budget 300)
- parameters (sw+curv, final grid): I.10.7 2240, I.12.11 2464, I.27.6 2240, I.37.4 2240, I.47.23 2240, I.50.26 2352, I.6.2 2128, I.6.2a 2016, toy_4d 2352, toy_bessel 2016, toy_expsin 2128, toy_xy 2128
- seconds per run (5 penalty weights): median 110

## Matched depth and size: per-task certificate ratio (theirs / ours), noise 0.05

- sw-id-d2+curv / rc+curv, M1: median 1.9, range 1.4 to 60.6 over 12 tasks
- sw-id-d2+curv / rc+curv, M2: median 2.7, range 0.7 to 4060.1 over 12 tasks
- params sw-id-d2+curv: [1344, 1568, 1344, 1344, 1344, 1456, 1232, 1120, 1456, 1120, 1232, 1232]; rc+curv: [1346, 1570, 1346, 1346, 1346, 1458, 1234, 1122, 1458, 1122, 1234, 1234]
- sw-id+curv / rc-d3+curv, M1: median 4.0, range 1.6 to 108.8 over 12 tasks
- sw-id+curv / rc-d3+curv, M2: median 6.7, range 1.4 to 6347.3 over 12 tasks
- params sw-id+curv: [2240, 2464, 2240, 2240, 2240, 2352, 2128, 2016, 2352, 2016, 2128, 2128]; rc-d3+curv: [2242, 2466, 2242, 2242, 2242, 2354, 2130, 2018, 2354, 2018, 2130, 2130]

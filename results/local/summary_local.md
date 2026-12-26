144 runs, 12 tasks

largest difference from the original run's test RMSE: 0.00e+00

| Variant | Certificate | order | runs | below measured | median ratio | min ratio |
|---|---|---|---|---|---|---|
| rc+curv | global | 1 | 72 | 0 | 3.8 | 1.15 |
| rc+curv | global | 2 | 72 | 0 | 14.0 | 2.21 |
| rc+curv | global | 3 | 66 | 0 | 26.8 | 1.93 |
| rc+curv | interval, cells | 1 | 72 | 0 | 3.7 | 1.15 |
| rc+curv | interval, cells | 2 | 72 | 0 | 13.2 | 1.81 |
| rc+curv | interval, cells | 3 | 66 | 0 | 23.1 | 1.60 |
| rc+curv | node-wise | 1 | 72 | 0 | 2.6 | 1.03 |
| rc+curv | node-wise | 2 | 72 | 0 | 8.6 | 1.74 |
| rc+curv | node-wise | 3 | 66 | 0 | 9.2 | 1.63 |
| rc+curv | node-wise + interval | 1 | 72 | 0 | 2.6 | 1.03 |
| rc+curv | node-wise + interval | 2 | 72 | 0 | 8.6 | 1.74 |
| rc+curv | node-wise + interval | 3 | 66 | 0 | 9.2 | 1.63 |
| rc+curv | node-wise + interval + cells | 1 | 72 | 0 | 2.5 | 1.03 |
| rc+curv | node-wise + interval + cells | 2 | 72 | 0 | 7.2 | 1.54 |
| rc+curv | node-wise + interval + cells | 3 | 66 | 0 | 7.0 | 1.32 |
| sig+curv | global | 1 | 72 | 0 | 15.7 | 6.19 |
| sig+curv | global | 2 | 72 | 0 | 151.4 | 30.92 |
| sig+curv | global | 3 | 66 | 0 | 1024.9 | 85.38 |
| sig+curv | interval, cells | 1 | 72 | 0 | 15.6 | 6.18 |
| sig+curv | interval, cells | 2 | 72 | 0 | 142.6 | 30.46 |
| sig+curv | interval, cells | 3 | 66 | 0 | 959.1 | 83.32 |
| sig+curv | node-wise | 1 | 72 | 0 | 7.7 | 3.05 |
| sig+curv | node-wise | 2 | 72 | 0 | 34.8 | 9.79 |
| sig+curv | node-wise | 3 | 66 | 0 | 114.4 | 12.88 |
| sig+curv | node-wise + interval | 1 | 72 | 0 | 7.7 | 3.05 |
| sig+curv | node-wise + interval | 2 | 72 | 0 | 34.8 | 9.79 |
| sig+curv | node-wise + interval | 3 | 66 | 0 | 114.4 | 12.88 |
| sig+curv | node-wise + interval + cells | 1 | 72 | 0 | 6.8 | 2.88 |
| sig+curv | node-wise + interval + cells | 2 | 72 | 0 | 26.5 | 8.10 |
| sig+curv | node-wise + interval + cells | 3 | 66 | 0 | 81.5 | 10.54 |

per-cell checks (orders 1 and 2, 2,300 points per run): 0 violations

Tightening of the best certificate over the global one (median over runs):
- rc+curv, order 1: 1.58x (range 1.02 to 2.18)
- rc+curv, order 2: 2.25x (range 1.02 to 4.10)
- rc+curv, order 3: 2.90x (range 1.04 to 6.76)
- sig+curv, order 1: 2.43x (range 1.60 to 4.99)
- sig+curv, order 2: 5.02x (range 2.58 to 14.97)
- sig+curv, order 3: 10.51x (range 3.99 to 41.64)

Sigmoid / RC best certificate, same task, noise and seed (median):
- order 1: 2.72 (range 1.01 to 6.55)
- order 2: 4.71 (range 0.63 to 59.57)
- order 3: 7.66 (range 0.59 to 535.17)

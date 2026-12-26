# E2e: where the certificate's looseness comes from

288 retrained networks; recorded certificates reproduced: 288 of 288


## M1, noise 0.05: median over tasks of the stage ratio (theirs | ours | theirs/ours)

| Stage | depth 2 theirs | depth 2 ours | depth 2 gap | depth 3 theirs | depth 3 ours | depth 3 gap |
|---|---|---|---|---|---|---|
| coefficient-difference bound vs exact edge sup | 1.00 | 1.11 | 0.90 | 1.00 | 1.17 | 0.85 |
| worst-case sigmoid slope vs largest seen | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| edge sup over whole grid vs over inputs received | 1.01 | 1.00 | 1.01 | 1.02 | 1.00 | 1.02 |
| edges at their worst at different points | 1.31 | 1.20 | 1.09 | 1.28 | 1.25 | 0.98 |
| layers at their worst at different points | 1.33 | 1.31 | 1.01 | 1.28 | 1.48 | 0.88 |
| signs cancelling through the chain of layers | 5.51 | 2.11 | 2.62 | 17.25 | 2.58 | 5.53 |
| total: certificate / measured | 11.83 | 4.00 | 2.08 | 36.06 | 5.90 | 4.32 |

## M1, noise 0.0: median over tasks of the stage ratio (theirs | ours | theirs/ours)

| Stage | depth 2 theirs | depth 2 ours | depth 2 gap | depth 3 theirs | depth 3 ours | depth 3 gap |
|---|---|---|---|---|---|---|
| coefficient-difference bound vs exact edge sup | 1.00 | 1.11 | 0.90 | 1.00 | 1.15 | 0.87 |
| worst-case sigmoid slope vs largest seen | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| edge sup over whole grid vs over inputs received | 1.02 | 1.00 | 1.02 | 1.03 | 1.00 | 1.02 |
| edges at their worst at different points | 1.30 | 1.17 | 1.08 | 1.38 | 1.23 | 1.09 |
| layers at their worst at different points | 1.42 | 1.23 | 1.14 | 1.59 | 1.44 | 1.06 |
| signs cancelling through the chain of layers | 6.38 | 2.22 | 2.87 | 19.92 | 2.57 | 8.47 |
| total: certificate / measured | 11.95 | 3.77 | 2.99 | 56.13 | 5.86 | 9.15 |

## M2, noise 0.05: median over tasks of the stage ratio (theirs | ours | theirs/ours)

| Stage | depth 2 theirs | depth 2 ours | depth 2 gap | depth 3 theirs | depth 3 ours | depth 3 gap |
|---|---|---|---|---|---|---|
| coefficient-difference bound vs exact edge sup | 1.00 | 1.13 | 0.89 | 1.00 | 1.22 | 0.82 |
| worst-case sigmoid slope vs largest seen | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| edge sup over whole grid vs over inputs received | 1.01 | 1.04 | 0.98 | 1.03 | 1.04 | 0.98 |
| edges at their worst at different points | 1.49 | 1.25 | 1.15 | 1.54 | 1.23 | 1.28 |
| layers at their worst at different points | 1.75 | 2.10 | 0.94 | 1.88 | 2.57 | 0.82 |
| signs cancelling through the chain of layers | 22.75 | 4.89 | 3.98 | 170.46 | 7.53 | 18.72 |
| total: certificate / measured | 90.93 | 14.78 | 3.32 | 542.56 | 35.29 | 14.97 |

## M2, noise 0.0: median over tasks of the stage ratio (theirs | ours | theirs/ours)

| Stage | depth 2 theirs | depth 2 ours | depth 2 gap | depth 3 theirs | depth 3 ours | depth 3 gap |
|---|---|---|---|---|---|---|
| coefficient-difference bound vs exact edge sup | 1.00 | 1.11 | 0.90 | 1.00 | 1.20 | 0.83 |
| worst-case sigmoid slope vs largest seen | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| edge sup over whole grid vs over inputs received | 1.02 | 1.05 | 0.98 | 1.04 | 1.09 | 0.97 |
| edges at their worst at different points | 1.52 | 1.15 | 1.28 | 1.80 | 1.17 | 1.46 |
| layers at their worst at different points | 2.09 | 1.89 | 1.08 | 2.55 | 2.30 | 1.05 |
| signs cancelling through the chain of layers | 36.13 | 4.90 | 6.08 | 402.60 | 7.36 | 60.05 |
| total: certificate / measured | 129.05 | 13.10 | 8.22 | 2021.13 | 28.61 | 71.81 |

## Largest sigmoid derivatives seen (u = 2 sigma - 1; worst case 0.5 and 0.192)

- u': median 0.5000, min 0.5000 over 360 layers
- u'': median 0.1925, min 0.1924 over 360 layers

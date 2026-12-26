| Training images | dense test acc % | ternary test acc % | penalty (dense - ternary) pp [95% CI] | seeds | diverged (dense, ternary) |
|---|---|---|---|---|---|
| 5000 | 75.86 | 76.00 | -0.14 [-0.52, +0.25] | 10 | 0, 0 |
| 15000 | 83.71 | 83.60 | +0.11 [-0.09, +0.31] | 10 | 0, 0 |
| 50000 | 87.72 | 86.72 | +1.00 [+0.64, +1.36] | 10 | 0, 0 |

**Primary:** change of the penalty from 5000 to 50000 images: Delta = +1.14 pp (Welch, 95% CI [+0.64, +1.63], 90% CI [+0.73, +1.54], df 17.9, p = 0.0001352); verdict by the pre-registered rule: **inconclusive**.
H1 (|change| >= 1 pp, two-sided): **not supported**.

Secondary: OLS slope of the per-seed penalty on log2(n/5000) = +0.345 pp per doubling (95% CI [+0.215, +0.475]), i.e. +1.14 pp over the 10-fold range (CI [+0.71, +1.58]); linearity check: P(15000) minus the line between the extremes = -0.30 pp.

Exploratory (uncorrected): training accuracy on the (unaugmented) training subset and the generalization gap (train - test, pp)

| Training images | arm | train acc % | test acc % | gap pp |
|---|---|---|---|---|
| 5000 | mlp_adamw | 100.00 | 75.86 | +24.14 |
| 5000 | tern_adamw | 99.99 | 76.00 | +24.00 |
| 15000 | mlp_adamw | 99.11 | 83.71 | +15.41 |
| 15000 | tern_adamw | 98.10 | 83.60 | +14.50 |
| 50000 | mlp_adamw | 93.19 | 87.72 | +5.47 |
| 50000 | tern_adamw | 91.25 | 86.72 | +4.53 |

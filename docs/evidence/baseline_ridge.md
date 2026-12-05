# Ridge benchmark (pre-holdout development data)

Generated 2026-12-04 18:09 UTC by `python -m research.baseline`. Exploratory benchmark; the frozen holdout was not read.

## Data

* Window: 2026-11-30 11:51:36+00:00 to 2026-12-03 21:13:23+00:00 (grid seconds on receive time, `ts_local`).
* Grid seconds: 292,908. Seconds with at least one stale stream (no message for more than 10 s): 7,082 (2.4%).
* Stale seconds by stream: spot 6,827, spot_trade 6,838, perp 7,034, perp_trade 6,905.
* A row is used only if all four streams are fresh from t - 300 s to t + h.

## h = 5 s

Labels defined on 286,026 of 292,908 grid seconds; usable rows after the gap rule: 282,935 (dropped 9,973). Label std 3.659 bp; exactly zero 20.1%.

**Pooled out-of-sample (folds 1–5, 236,982 rows):** R²_zero 0.01825, IC 0.1356, rank IC 0.2521, directional accuracy |y| > 1 bp 0.629 (n = 116,879), RMSE 3.8109 bp vs 3.8461 bp for the zero forecast.

| fold | test from (UTC) | n train | n test | alpha | R²_zero | IC | rank IC | dir acc >0.5 bp | dir acc >1 bp | dir acc >2 bp | RMSE bp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-01 01:29 | 45,948 | 42,519 | 0.1 | 0.04647 | 0.2182 | 0.3154 | 0.668 | 0.670 | 0.661 | 2.1144 |
| 2 | 2026-12-01 15:02 | 88,467 | 48,766 | 0.1 | 0.07376 | 0.2750 | 0.3657 | 0.691 | 0.696 | 0.701 | 1.7484 |
| 3 | 2026-12-02 04:34 | 137,233 | 48,767 | 0.1 | 0.05811 | 0.2415 | 0.3408 | 0.681 | 0.675 | 0.667 | 1.7608 |
| 4 | 2026-12-02 18:07 | 186,000 | 48,163 | 0 | 0.03254 | 0.1798 | 0.2895 | 0.654 | 0.650 | 0.626 | 2.5536 |
| 5 | 2026-12-03 07:40 | 234,163 | 48,767 | 0 | 0.00863 | 0.0955 | 0.1070 | 0.546 | 0.549 | 0.554 | 7.3537 |

Direction-accuracy sample sizes (pooled): |y| > 0.5 bp: 150,823, |y| > 1 bp: 116,879, |y| > 2 bp: 70,662

Standardised coefficients by fold (bp per standard deviation of the feature), and each feature's own out-of-sample IC by fold:

| feature | coef f1 | coef f2 | coef f3 | coef f4 | coef f5 | IC f1 | IC f2 | IC f3 | IC f4 | IC f5 |
|---|---|---|---|---|---|---|---|---|---|---|
| qi_spot | +0.2155 | +0.2164 | +0.2124 | +0.2065 | +0.2106 | 0.207 | 0.261 | 0.225 | 0.165 | 0.084 |
| qi_perp | +0.2116 | +0.1922 | +0.2001 | +0.2208 | +0.2216 | 0.162 | 0.214 | 0.201 | 0.146 | 0.065 |
| ofi_spot_5s | +0.0170 | +0.0440 | +0.0495 | +0.0658 | +0.0684 | 0.108 | 0.132 | 0.094 | 0.065 | -0.013 |
| flow_spot_5s | -0.0211 | -0.0193 | -0.0151 | -0.0190 | -0.0233 | 0.051 | 0.033 | 0.008 | -0.016 | -0.043 |
| flow_spot_30s | -0.0226 | -0.0193 | -0.0071 | -0.0050 | -0.0217 | 0.007 | 0.021 | 0.012 | -0.016 | -0.009 |
| flow_perp_5s | +0.0740 | +0.0722 | +0.0602 | +0.0682 | +0.0638 | 0.060 | 0.045 | 0.047 | 0.031 | -0.005 |
| ret_spot_5s | -0.0571 | -0.0530 | -0.0521 | -0.2061 | -0.2547 | 0.071 | 0.084 | 0.045 | 0.024 | -0.017 |
| ret_spot_30s | -0.0024 | +0.0258 | +0.0132 | +0.0145 | +0.0126 | 0.055 | 0.033 | 0.031 | 0.007 | 0.021 |
| ret_perp_5s | +0.0330 | +0.0182 | +0.0210 | +0.1403 | +0.1850 | 0.092 | 0.117 | 0.072 | 0.038 | -0.010 |
| basis_dev | +0.1296 | +0.1263 | +0.1290 | +0.1127 | +0.1025 | 0.133 | 0.178 | 0.142 | 0.092 | 0.079 |

## h = 30 s

Labels defined on 285,751 of 292,908 grid seconds; usable rows after the gap rule: 282,835 (dropped 10,073). Label std 9.111 bp; exactly zero 0.9%.

**Pooled out-of-sample (folds 1–5, 236,911 rows):** R²_zero 0.00612, IC 0.0795, rank IC 0.1043, directional accuracy |y| > 3 bp 0.560 (n = 122,646), RMSE 9.5327 bp vs 9.5620 bp for the zero forecast.

| fold | test from (UTC) | n train | n test | alpha | R²_zero | IC | rank IC | dir acc >1 bp | dir acc >3 bp | dir acc >5 bp | RMSE bp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-01 01:29 | 45,894 | 42,464 | 1 | 0.01047 | 0.1196 | 0.1383 | 0.563 | 0.576 | 0.576 | 5.7082 |
| 2 | 2026-12-01 15:02 | 88,358 | 48,763 | 0 | 0.01745 | 0.1337 | 0.1543 | 0.571 | 0.593 | 0.594 | 4.7204 |
| 3 | 2026-12-02 04:34 | 137,121 | 48,763 | 0.1 | 0.01343 | 0.1168 | 0.1379 | 0.563 | 0.582 | 0.586 | 4.6083 |
| 4 | 2026-12-02 18:07 | 185,884 | 48,158 | 1 | 0.00895 | 0.0985 | 0.1135 | 0.560 | 0.568 | 0.563 | 6.4751 |
| 5 | 2026-12-03 07:40 | 234,042 | 48,763 | 0 | 0.00413 | 0.0661 | 0.0475 | 0.520 | 0.520 | 0.523 | 18.1162 |

Direction-accuracy sample sizes (pooled): |y| > 1 bp: 192,590, |y| > 3 bp: 122,646, |y| > 5 bp: 78,046

Standardised coefficients by fold (bp per standard deviation of the feature), and each feature's own out-of-sample IC by fold:

| feature | coef f1 | coef f2 | coef f3 | coef f4 | coef f5 | IC f1 | IC f2 | IC f3 | IC f4 | IC f5 |
|---|---|---|---|---|---|---|---|---|---|---|
| qi_spot | +0.1434 | +0.1202 | +0.2087 | +0.1676 | +0.1450 | 0.101 | 0.142 | 0.111 | 0.077 | 0.032 |
| qi_perp | +0.1595 | +0.3058 | +0.2771 | +0.1688 | +0.3429 | 0.080 | 0.114 | 0.102 | 0.078 | 0.026 |
| ofi_spot_5s | +0.0395 | +0.2296 | +0.1085 | +0.0581 | +0.1637 | 0.081 | 0.059 | 0.056 | 0.036 | 0.009 |
| flow_spot_5s | -0.0505 | -0.1026 | -0.0801 | -0.0322 | -0.0865 | 0.007 | 0.022 | 0.012 | -0.019 | -0.010 |
| flow_spot_30s | -0.0222 | -0.1121 | -0.0320 | -0.0039 | -0.1022 | -0.024 | 0.025 | 0.024 | -0.010 | -0.019 |
| flow_perp_5s | +0.0194 | +0.1956 | +0.1298 | +0.0355 | +0.1177 | 0.046 | 0.030 | 0.012 | 0.011 | 0.039 |
| ret_spot_5s | +0.0002 | -0.3762 | -0.0780 | +0.0011 | -0.1606 | 0.056 | 0.032 | 0.031 | 0.007 | 0.021 |
| ret_spot_30s | +0.0281 | +0.1903 | +0.0902 | +0.0389 | +0.1547 | 0.062 | 0.013 | 0.016 | 0.037 | 0.065 |
| ret_perp_5s | +0.0266 | +0.1807 | -0.0021 | +0.0249 | -0.0202 | 0.067 | 0.049 | 0.042 | 0.013 | 0.033 |
| basis_dev | +0.1284 | +0.2130 | +0.2117 | +0.1280 | +0.2569 | 0.068 | 0.099 | 0.073 | 0.066 | 0.088 |

## Method

* Features: research/features.py (10 causal features from the best bid/ask and trades of spot and perp).
* Model: ridge without intercept on winsorised, standardised features; everything fitted on training rows only (research/models.py).
* Validation: 6 equal-time blocks, expanding-window walk-forward, training labels purged so that t + h is before the test block (research/validation.py). Alpha chosen per fold on the last 20% of the training data from [0.0, 0.001, 0.01, 0.1, 1.0, 10.0].
* Overlapping labels and volatility clustering make neighbouring rows dependent. No independence-based effective sample size is claimed; inspect fold stability.

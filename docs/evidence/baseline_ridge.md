# Ridge benchmark (pre-holdout development data)

Generated 2026-12-06 18:46 UTC by `python -m research.baseline`. Exploratory benchmark; the frozen holdout was not read.

## Data

* Window: 2026-11-30 11:51:36+00:00 to 2026-12-03 21:13:23+00:00 (grid seconds on receive time, `ts_local`).
* Grid seconds: 292,908. Seconds with at least one stale stream (no message for more than 10 s): 7,082 (2.4%).
* Stale seconds by stream: spot 6,827, spot_trade 6,838, perp 7,034, perp_trade 6,905.
* Late seconds by stream (a message received more than 1 s after its exchange time): spot 255, perp_trade 75, perp 181.
* A row is used only if all four streams are fresh and none is late from t - 300 s to t, and the spot quote is fresh and on time from t to t + h (the label window).

## h = 5 s

Labels defined on 286,026 of 292,908 grid seconds; usable rows after the gap and late-delivery rules: 277,472 (dropped 15,436). Label std 3.587 bp; exactly zero 20.2%.

**Pooled out-of-sample (folds 1–5, 231,825 rows):** R²_zero 0.01755, IC 0.1332, rank IC 0.2491, directional accuracy |y| > 1 bp 0.628 (n = 113,904), RMSE 3.7335 bp vs 3.7667 bp for the zero forecast.

| fold | test from (UTC) | n train | n test | alpha | R²_zero | IC | rank IC | dir acc >0.5 bp | dir acc >1 bp | dir acc >2 bp | RMSE bp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-01 01:29 | 45,642 | 40,713 | 1 | 0.03927 | 0.2131 | 0.3110 | 0.667 | 0.665 | 0.655 | 2.1369 |
| 2 | 2026-12-01 15:02 | 86,355 | 48,459 | 0.1 | 0.07378 | 0.2751 | 0.3660 | 0.691 | 0.696 | 0.701 | 1.7480 |
| 3 | 2026-12-02 04:34 | 134,814 | 48,463 | 0.1 | 0.05842 | 0.2420 | 0.3418 | 0.681 | 0.676 | 0.668 | 1.7605 |
| 4 | 2026-12-02 18:07 | 183,277 | 47,600 | 0 | 0.03253 | 0.1797 | 0.2887 | 0.654 | 0.649 | 0.626 | 2.5661 |
| 5 | 2026-12-03 07:40 | 230,877 | 46,590 | 0 | 0.00753 | 0.0883 | 0.1042 | 0.544 | 0.547 | 0.552 | 7.2275 |

Direction-accuracy sample sizes (pooled): |y| > 0.5 bp: 147,158, |y| > 1 bp: 113,904, |y| > 2 bp: 68,568

Standardised coefficients by fold (bp per standard deviation of the feature), and each feature's own out-of-sample IC by fold:

| feature | coef f1 | coef f2 | coef f3 | coef f4 | coef f5 | IC f1 | IC f2 | IC f3 | IC f4 | IC f5 |
|---|---|---|---|---|---|---|---|---|---|---|
| qi_spot | +0.1467 | +0.2183 | +0.2136 | +0.2083 | +0.2120 | 0.203 | 0.261 | 0.225 | 0.164 | 0.083 |
| qi_perp | +0.1357 | +0.1905 | +0.1989 | +0.2196 | +0.2208 | 0.159 | 0.214 | 0.201 | 0.146 | 0.066 |
| ofi_spot_5s | +0.0235 | +0.0459 | +0.0515 | +0.0684 | +0.0705 | 0.106 | 0.132 | 0.095 | 0.065 | -0.017 |
| flow_spot_5s | -0.0098 | -0.0205 | -0.0151 | -0.0190 | -0.0231 | 0.051 | 0.033 | 0.008 | -0.016 | -0.045 |
| flow_spot_30s | -0.0138 | -0.0207 | -0.0083 | -0.0056 | -0.0222 | 0.006 | 0.021 | 0.013 | -0.016 | -0.010 |
| flow_perp_5s | +0.0323 | +0.0709 | +0.0583 | +0.0669 | +0.0626 | 0.058 | 0.045 | 0.047 | 0.031 | -0.017 |
| ret_spot_5s | -0.0027 | -0.0476 | -0.0485 | -0.1932 | -0.2470 | 0.069 | 0.083 | 0.045 | 0.023 | -0.020 |
| ret_spot_30s | +0.0023 | +0.0253 | +0.0126 | +0.0134 | +0.0118 | 0.053 | 0.032 | 0.031 | 0.007 | 0.015 |
| ret_perp_5s | +0.0197 | +0.0112 | +0.0154 | +0.1245 | +0.1751 | 0.088 | 0.117 | 0.073 | 0.038 | -0.018 |
| basis_dev | +0.0943 | +0.1197 | +0.1259 | +0.1115 | +0.1012 | 0.123 | 0.180 | 0.142 | 0.092 | 0.021 |

## h = 30 s

Labels defined on 285,751 of 292,908 grid seconds; usable rows after the gap and late-delivery rules: 277,072 (dropped 15,836). Label std 8.863 bp; exactly zero 0.9%.

**Pooled out-of-sample (folds 1–5, 231,479 rows):** R²_zero 0.00480, IC 0.0696, rank IC 0.1018, directional accuracy |y| > 3 bp 0.559 (n = 119,430), RMSE 9.2626 bp vs 9.2849 bp for the zero forecast.

| fold | test from (UTC) | n train | n test | alpha | R²_zero | IC | rank IC | dir acc >1 bp | dir acc >3 bp | dir acc >5 bp | RMSE bp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-01 01:29 | 45,563 | 40,533 | 1 | 0.01000 | 0.1156 | 0.1347 | 0.561 | 0.573 | 0.572 | 5.7302 |
| 2 | 2026-12-01 15:02 | 86,096 | 48,431 | 0 | 0.01774 | 0.1345 | 0.1554 | 0.573 | 0.594 | 0.595 | 4.7143 |
| 3 | 2026-12-02 04:34 | 134,527 | 48,459 | 0.1 | 0.01359 | 0.1173 | 0.1385 | 0.564 | 0.582 | 0.586 | 4.6074 |
| 4 | 2026-12-02 18:07 | 182,986 | 47,595 | 1 | 0.00886 | 0.0982 | 0.1128 | 0.560 | 0.568 | 0.563 | 6.5062 |
| 5 | 2026-12-03 07:40 | 230,581 | 46,461 | 0 | 0.00213 | 0.0473 | 0.0365 | 0.516 | 0.516 | 0.519 | 17.6106 |

Direction-accuracy sample sizes (pooled): |y| > 1 bp: 188,084, |y| > 3 bp: 119,430, |y| > 5 bp: 75,693

Standardised coefficients by fold (bp per standard deviation of the feature), and each feature's own out-of-sample IC by fold:

| feature | coef f1 | coef f2 | coef f3 | coef f4 | coef f5 | IC f1 | IC f2 | IC f3 | IC f4 | IC f5 |
|---|---|---|---|---|---|---|---|---|---|---|
| qi_spot | +0.1438 | +0.1238 | +0.2117 | +0.1683 | +0.1471 | 0.098 | 0.143 | 0.111 | 0.076 | 0.028 |
| qi_perp | +0.1610 | +0.3042 | +0.2770 | +0.1693 | +0.3431 | 0.079 | 0.114 | 0.103 | 0.078 | 0.023 |
| ofi_spot_5s | +0.0410 | +0.2274 | +0.1088 | +0.0583 | +0.1664 | 0.078 | 0.058 | 0.056 | 0.036 | -0.011 |
| flow_spot_5s | -0.0509 | -0.1101 | -0.0835 | -0.0334 | -0.0875 | 0.006 | 0.022 | 0.013 | -0.019 | -0.012 |
| flow_spot_30s | -0.0220 | -0.1067 | -0.0278 | -0.0009 | -0.1000 | -0.024 | 0.025 | 0.026 | -0.010 | -0.025 |
| flow_perp_5s | +0.0188 | +0.1829 | +0.1214 | +0.0319 | +0.1124 | 0.041 | 0.030 | 0.012 | 0.011 | 0.017 |
| ret_spot_5s | +0.0009 | -0.3539 | -0.0732 | +0.0003 | -0.1448 | 0.052 | 0.032 | 0.031 | 0.007 | 0.014 |
| ret_spot_30s | +0.0291 | +0.1938 | +0.0913 | +0.0392 | +0.1566 | 0.062 | 0.013 | 0.017 | 0.038 | 0.046 |
| ret_perp_5s | +0.0269 | +0.1595 | -0.0099 | +0.0227 | -0.0412 | 0.062 | 0.048 | 0.042 | 0.012 | 0.014 |
| basis_dev | +0.1284 | +0.2034 | +0.2078 | +0.1263 | +0.2557 | 0.063 | 0.101 | 0.073 | 0.066 | 0.029 |

## Method

* Features: research/features.py (10 causal features from the best bid/ask and trades of spot and perp).
* Model: ridge without intercept on winsorised, standardised features; everything fitted on training rows only (research/models.py).
* Validation: 6 equal-time blocks, expanding-window walk-forward, training labels purged so that t + h is before the test block (research/validation.py). Alpha chosen per fold on the last 20% of the training data from [0.0, 0.001, 0.01, 0.1, 1.0, 10.0].
* Overlapping labels and volatility clustering make neighbouring rows dependent. No independence-based effective sample size is claimed; inspect fold stability.

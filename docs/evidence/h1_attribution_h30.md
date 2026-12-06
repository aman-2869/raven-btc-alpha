# H1 mechanism check: attribution of the residual LightGBM on basic ridge (h = 30 s, `res_lgbm`)

Generated 2026-12-06 18:43 UTC by `python -m research.attribution`. Development data only; the frozen holdout was not read.

Depth group (fixed before computing, see the module docstring), columns present in this build: `logd1_spot`, `logd1_perp`, `dlogd1_spot_5s`, `dlogd1_perp_5s`, `logd1_std_spot_30s`, `ofi_depth_spot_5s`, `aggr_depth_spot_5s`, `pflow_sdepth_5s`.

Refit check, largest |difference| from the stored Stage 4 tree predictions, by fold: 0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00.

## Grouped permutation importance (test blocks)

Increase in squared error when a group's columns are shuffled together (5 shuffles). Above zero = positive in at least 4 of 5 folds and the 95% interval above zero (entry 1 rule). As a share of the residual model's gain over basic ridge.

| group | features (last fold) | ΔR²_zero lost | share of the residual gain | 95% CI (bp²) | folds > 0 | above zero? | mean \|SHAP\| share |
|---|---|---|---|---|---|---|---|
| F1_book | 12 | -0.00000 | +0% | [-0.00280, +0.00261] | 4/5 | no | 0.08 |
| F4_liquidity | 13 | -0.00005 | +2% | [-0.15455, +0.15786] | 3/5 | no | 0.09 |
| depth (H1) | 8 | -0.00009 | +3% | [-0.02079, +0.00327] | 2/5 | no | 0.03 |
| F10_signature | 4 | -0.00016 | +5% | [-0.04791, +0.01701] | 3/5 | no | 0.18 |
| F6_crossmarket | 17 | -0.00034 | +11% | [-0.14497, +0.09492] | 2/5 | no | 0.11 |
| F2_ofi | 8 | -0.00117 | +39% | [-0.26088, +0.06062] | 3/5 | no | 0.07 |
| F3_trades | 15 | -0.00138 | +46% | [-0.34441, +0.09886] | 2/5 | no | 0.46 |

## Ablations (residual LightGBM refitted on a subset; Stage 4 hyperparameters, rounds and gamma re-chosen on the inner block)

| model | R²_zero | vs | ΔR²_zero | 95% CI (bp²) | folds > 0 | improves? |
|---|---|---|---|---|---|---|
| basic ridge | +0.00480 | | | | | |
| residual LightGBM, all features (Stage 4) | +0.00178 | | | | | |
| residual LightGBM, no depth | +0.00205 | basic ridge | -0.00275 | [-0.76066, +0.32267] | 1/5 | no |
| residual LightGBM, no depth | +0.00205 | all features | +0.00028 | [-0.04303, +0.09129] | 3/5 | no |
| residual LightGBM, depth only | +0.00481 | basic ridge | +0.00001 | [-0.01530, +0.01632] | 1/5 | no |
| residual LightGBM, depth only | +0.00481 | all features | +0.00304 | [-0.31149, +0.80128] | 4/5 | no |

Ablation details by fold: fold 1: no depth gamma 1, 5 rounds, 62 features, depth only gamma 0, 1 rounds, 8 features; fold 2: no depth gamma 1, 1 rounds, 63 features, depth only gamma 1, 10 rounds, 8 features; fold 3: no depth gamma 1, 1 rounds, 64 features, depth only gamma 0, 1 rounds, 8 features; fold 4: no depth gamma 1, 17 rounds, 64 features, depth only gamma 0, 1 rounds, 8 features; fold 5: no depth gamma 1, 40 rounds, 64 features, depth only gamma 1, 3 rounds, 8 features

## Top 15 features by mean |SHAP| share, last fold

| feature | family | in depth group | share |
|---|---|---|---|
| ntr_perp_5s | F3_trades |  | 0.221 |
| ntr_spot_30s | F3_trades |  | 0.183 |
| ofi_pos_spot_5s | F2_ofi |  | 0.145 |
| depl_ask_spot_5s | F4_liquidity |  | 0.078 |
| depl_bid_spot_5s | F4_liquidity |  | 0.077 |
| cimb_spot_30s | F3_trades |  | 0.056 |
| ret_spot_30s | F6_crossmarket |  | 0.056 |
| large_net_spot_30s | F3_trades |  | 0.032 |
| area_os_30s | F10_signature |  | 0.022 |
| relint_30s | F6_crossmarket |  | 0.016 |
| ofi_neg_spot_5s | F2_ofi |  | 0.011 |
| qi_spot | F1_book |  | 0.009 |
| deplimb_perp_5s | F4_liquidity |  | 0.009 |
| ofi_perp_5s | F2_ofi |  | 0.008 |
| avgsize_spot_30s | F3_trades |  | 0.008 |

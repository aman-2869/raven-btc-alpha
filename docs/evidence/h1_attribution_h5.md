# H1 mechanism check: attribution of the residual LightGBM on basic ridge (h = 5 s, `res_lgbm`)

Generated 2026-12-06 18:32 UTC by `python -m research.attribution`. Development data only; the frozen holdout was not read.

Depth group (fixed before computing, see the module docstring), columns present in this build: `logd1_spot`, `logd1_perp`, `dlogd1_spot_5s`, `dlogd1_perp_5s`, `logd1_std_spot_30s`, `ofi_depth_spot_5s`, `aggr_depth_spot_5s`, `pflow_sdepth_5s`.

Refit check, largest |difference| from the stored Stage 4 tree predictions, by fold: 0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00, 0.0e+00.

## Grouped permutation importance (test blocks)

Increase in squared error when a group's columns are shuffled together (5 shuffles). Above zero = positive in at least 4 of 5 folds and the 95% interval above zero (entry 1 rule). As a share of the residual model's gain over basic ridge.

| group | features (last fold) | ΔR²_zero lost | share of the residual gain | 95% CI (bp²) | folds > 0 | above zero? | mean \|SHAP\| share |
|---|---|---|---|---|---|---|---|
| F6_crossmarket | 17 | +0.00113 | -32% | [+0.00706, +0.02473] | 5/5 | yes | 0.29 |
| F1_book | 12 | +0.00048 | -14% | [+0.00485, +0.00893] | 5/5 | yes | 0.14 |
| F4_liquidity | 13 | +0.00022 | -6% | [-0.00776, +0.01326] | 3/5 | no | 0.16 |
| depth (H1) | 8 | -0.00005 | +1% | [-0.00469, +0.00335] | 3/5 | no | 0.07 |
| F10_signature | 4 | -0.00037 | +10% | [-0.01284, +0.00254] | 3/5 | no | 0.08 |
| F2_ofi | 8 | -0.00067 | +19% | [-0.01716, -0.00208] | 3/5 | no | 0.12 |
| F3_trades | 15 | -0.00099 | +28% | [-0.04548, +0.01501] | 2/5 | no | 0.21 |

## Ablations (residual LightGBM refitted on a subset; Stage 4 hyperparameters, rounds and gamma re-chosen on the inner block)

| model | R²_zero | vs | ΔR²_zero | 95% CI (bp²) | folds > 0 | improves? |
|---|---|---|---|---|---|---|
| basic ridge | +0.01755 | | | | | |
| residual LightGBM, all features (Stage 4) | +0.01397 | | | | | |
| residual LightGBM, no depth | +0.01447 | basic ridge | -0.00308 | [-0.08810, -0.00310] | 3/5 | no |
| residual LightGBM, no depth | +0.01447 | all features | +0.00050 | [+0.00042, +0.01363] | 4/5 | yes |
| residual LightGBM, depth only | +0.01777 | basic ridge | +0.00022 | [-0.00040, +0.00676] | 1/5 | no |
| residual LightGBM, depth only | +0.01777 | all features | +0.00380 | [+0.01141, +0.09978] | 3/5 | no |

Ablation details by fold: fold 1: no depth gamma 0.75, 32 rounds, 62 features, depth only gamma 0, 2 rounds, 8 features; fold 2: no depth gamma 1, 19 rounds, 63 features, depth only gamma 1, 2 rounds, 8 features; fold 3: no depth gamma 1, 4 rounds, 64 features, depth only gamma 0, 1 rounds, 8 features; fold 4: no depth gamma 1, 66 rounds, 64 features, depth only gamma 0, 1 rounds, 8 features; fold 5: no depth gamma 1, 119 rounds, 64 features, depth only gamma 1, 11 rounds, 8 features

## Top 15 features by mean |SHAP| share, last fold

| feature | family | in depth group | share |
|---|---|---|---|
| ntr_perp_5s | F3_trades |  | 0.260 |
| deplimb_spot_5s | F4_liquidity |  | 0.076 |
| area_os_30s | F10_signature |  | 0.072 |
| ofi_pos_spot_5s | F2_ofi |  | 0.053 |
| qi_bybit_perp | F6_crossmarket |  | 0.048 |
| depl_bid_spot_5s | F4_liquidity |  | 0.042 |
| depl_ask_spot_5s | F4_liquidity |  | 0.041 |
| area_os_10s | F10_signature |  | 0.034 |
| qi_spot | F1_book |  | 0.028 |
| ret_spot_5s | F6_crossmarket |  | 0.027 |
| logd1_std_spot_30s | F4_liquidity | yes | 0.023 |
| vwapdev_spot_30s | F3_trades |  | 0.023 |
| ntr_spot_30s | F3_trades |  | 0.021 |
| ofi_depth_spot_5s | F2_ofi | yes | 0.021 |
| depl_bid_perp_5s | F4_liquidity |  | 0.020 |

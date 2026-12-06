# Stage 3: tabular models (development data, purged walk-forward)

Generated 2026-12-06 18:43 UTC by `python -m research.tabular report`. Features: `features_1796039496_1796332403.parquet`. The frozen holdout was not read.

## h = 5 s

231,825 out-of-sample rows (folds 1–5), identical timestamps for every model.

| model | R²_zero | IC | rank IC | dir. acc. \|y\| > 1 bp | RMSE bp | MAE bp | folds with R²_zero > 0 |
|---|---|---|---|---|---|---|---|
| zero | +0.00000 | n/a | n/a | 0.000 | 3.7667 | 2.0023 | 0/5 |
| ridge_basic | +0.01755 | +0.1332 | +0.2491 | 0.628 | 3.7335 | 2.0011 | 5/5 |
| ridge_ref | +0.01824 | +0.1356 | +0.2539 | 0.630 | 3.7321 | 2.0008 | 5/5 |
| spline_lean1 | +0.01930 | +0.1393 | +0.2536 | 0.631 | 3.7301 | 1.9952 | 5/5 |
| ridge_full | +0.01790 | +0.1343 | +0.2471 | 0.629 | 3.7328 | 1.9997 | 5/5 |
| res_lgbm | +0.01397 | +0.1227 | +0.2386 | 0.627 | 3.7403 | 2.0045 | 5/5 |

R²_zero by fold:

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| zero | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 |
| ridge_basic | +0.03927 | +0.07378 | +0.05842 | +0.03253 | +0.00753 |
| ridge_ref | +0.04251 | +0.07623 | +0.06146 | +0.03328 | +0.00775 |
| spline_lean1 | +0.04479 | +0.07689 | +0.06297 | +0.03472 | +0.00865 |
| ridge_full | +0.04231 | +0.07542 | +0.05938 | +0.03458 | +0.00733 |
| res_lgbm | +0.03682 | +0.07487 | +0.05882 | +0.03187 | +0.00291 |

Paired comparisons (squared-error gain, positive = the model is better; the test fixed in DECISIONS.md entry 1: gain > 0 in at least 4 of 5 folds and the 5-minute block-bootstrap 95% interval above zero):

| model | vs | ΔR²_zero | mean gain (bp²) | 95% CI | folds > 0 | improves? |
|---|---|---|---|---|---|---|
| ridge_ref | ridge_basic | +0.00069 | +0.00980 | [+0.00629, +0.01314] | 5/5 | yes |
| spline_lean1 | ridge_basic | +0.00175 | +0.02480 | [+0.01852, +0.03144] | 5/5 | yes |
| ridge_full | ridge_basic | +0.00035 | +0.00501 | [-0.01234, +0.02201] | 4/5 | no |
| res_lgbm | ridge_basic | -0.00358 | -0.05080 | [-0.09734, -0.00713] | 2/5 | no |
| spline_lean1 | ridge_ref | +0.00106 | +0.01500 | [+0.00994, +0.02027] | 5/5 | yes |
| ridge_full | ridge_ref | -0.00034 | -0.00478 | [-0.02242, +0.01289] | 1/5 | no |
| spline_lean1 | ridge_full | +0.00139 | +0.01978 | [+0.00295, +0.03719] | 5/5 | yes |
| res_lgbm | ridge_full | -0.00393 | -0.05581 | [-0.10609, -0.00907] | 0/5 | no |

Stage 4, ridge + gamma × residual tree. gamma chosen on the inner validation block (least-squares gamma in brackets); test R²_zero of the tree on ridge's test errors; test R²_zero with gamma forced to 1:

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| res_lgbm gamma | 0.75 (+0.65) | 1 (+1.02) | 1 (+1.65) | 1 (+0.88) | 1 (+1.00) |
| res_lgbm rounds | 107 | 23 | 4 | 133 | 114 |
| res_lgbm tree on errors | -0.00454 | +0.00117 | +0.00042 | -0.00068 | -0.00465 |
| res_lgbm gamma = 1 | +0.03491 | +0.07487 | +0.05882 | +0.03187 | +0.00291 |

ridge_basic R²_zero on the training rows, out-of-fold (purged 5-fold) vs in-sample, by fold: +0.0331 / +0.0325; +0.0423 / +0.0456; +0.0529 / +0.0558; +0.0550 / +0.0563; +0.0479 / +0.0487.

Model details by fold:

* zero, fold 1: train 45,642, test 40,713 (0.0 s)
* zero, fold 2: train 86,355, test 48,459 (0.0 s)
* zero, fold 3: train 134,814, test 48,463 (0.0 s)
* zero, fold 4: train 183,277, test 47,600 (0.0 s)
* zero, fold 5: train 230,877, test 46,590 (0.0 s)
* ridge_basic, fold 1: train 45,642, test 40,713, alpha 1 (0.1 s)
* ridge_basic, fold 2: train 86,355, test 48,459, alpha 0.1 (0.2 s)
* ridge_basic, fold 3: train 134,814, test 48,463, alpha 0.1 (0.2 s)
* ridge_basic, fold 4: train 183,277, test 47,600, alpha 0 (0.4 s)
* ridge_basic, fold 5: train 230,877, test 46,590, alpha 0 (0.4 s)
* ridge_ref, fold 1: train 45,642, test 40,713, alpha 1, 11 features after screening (0.1 s)
* ridge_ref, fold 2: train 86,355, test 48,459, alpha 0.1, 11 features after screening (0.2 s)
* ridge_ref, fold 3: train 134,814, test 48,463, alpha 0.1, 11 features after screening (0.3 s)
* ridge_ref, fold 4: train 183,277, test 47,600, alpha 0, 11 features after screening (0.4 s)
* ridge_ref, fold 5: train 230,877, test 46,590, alpha 0, 11 features after screening (0.6 s)
* spline_lean1, fold 1: train 45,642, test 40,713, alpha 1, 15 features after screening (0.1 s)
* spline_lean1, fold 2: train 86,355, test 48,459, alpha 0.1, 15 features after screening (0.3 s)
* spline_lean1, fold 3: train 134,814, test 48,463, alpha 0.1, 15 features after screening (0.5 s)
* spline_lean1, fold 4: train 183,277, test 47,600, alpha 0, 15 features after screening (0.6 s)
* spline_lean1, fold 5: train 230,877, test 46,590, alpha 0, 15 features after screening (0.8 s)
* ridge_full, fold 1: train 45,642, test 40,713, alpha 1, 68 features after screening (60.1 s)
* ridge_full, fold 2: train 86,355, test 48,459, alpha 0.1, 68 features after screening (74.9 s)
* ridge_full, fold 3: train 134,814, test 48,463, alpha 1, 69 features after screening (78.9 s)
* ridge_full, fold 4: train 183,277, test 47,600, alpha 0.1, 69 features after screening (79.4 s)
* ridge_full, fold 5: train 230,877, test 46,590, alpha 0.01, 69 features after screening (80.3 s)
* res_lgbm, fold 1: train 45,642, test 40,713, alpha 1, chosen {'num_leaves': 8, 'min_data_in_leaf': 500, 'lambda_l2': 1.0}, 107 rounds, gamma 0.75, 67 features after screening (54.7 s)
* res_lgbm, fold 2: train 86,355, test 48,459, alpha 0.1, chosen {'num_leaves': 16, 'min_data_in_leaf': 2000, 'lambda_l2': 1.0}, 23 rounds, gamma 1, 68 features after screening (78.9 s)
* res_lgbm, fold 3: train 134,814, test 48,463, alpha 0.1, chosen {'num_leaves': 8, 'min_data_in_leaf': 2000, 'lambda_l2': 1.0}, 4 rounds, gamma 1, 69 features after screening (82.5 s)
* res_lgbm, fold 4: train 183,277, test 47,600, alpha 0, chosen {'num_leaves': 16, 'min_data_in_leaf': 2000, 'lambda_l2': 1.0}, 133 rounds, gamma 1, 69 features after screening (92.7 s)
* res_lgbm, fold 5: train 230,877, test 46,590, alpha 0, chosen {'num_leaves': 4, 'min_data_in_leaf': 500, 'lambda_l2': 10.0}, 114 rounds, gamma 1, 69 features after screening (93.2 s)

Screening (fitted per fold on training rows; dropped features with the reason in the first fold that dropped them):

* basis_z: |rho| 0.995 with basis_dev (dropped in 5/5 folds)
* cancel_ask_perp_5s: |rho| 1.000 with depl_ask_perp_5s (dropped in 5/5 folds)
* cancel_ask_spot_5s: |rho| 0.999 with depl_ask_spot_5s (dropped in 5/5 folds)
* cancel_bid_perp_5s: |rho| 1.000 with depl_bid_perp_5s (dropped in 5/5 folds)
* cancel_bid_spot_5s: |rho| 1.000 with depl_bid_spot_5s (dropped in 5/5 folds)
* flow_perp_5s: |rho| 0.992 with pflow_sdepth_5s (dropped in 5/5 folds)
* flow_spot_5s: |rho| 0.995 with aggr_depth_spot_5s (dropped in 5/5 folds)
* large_net_spot_30s: |rho| 0.966 with flow_spot_30s (dropped in 2/5 folds)
* ofi_spot_5s: |rho| 0.990 with ofi_depth_spot_5s (dropped in 5/5 folds)
* repl_ask_perp_5s: |rho| 0.966 with depl_ask_perp_5s (dropped in 5/5 folds)
* repl_bid_perp_5s: |rho| 0.963 with depl_bid_perp_5s (dropped in 5/5 folds)
* ret_perp_30s: |rho| 0.992 with ret_spot_30s (dropped in 5/5 folds)
* spread_perp: near-constant (mode share 99.6%) (dropped in 5/5 folds)
Enhanced-ridge coefficients with the same sign in every fold that kept the same features (3 folds): 42 of 69.

## h = 30 s

231,479 out-of-sample rows (folds 1–5), identical timestamps for every model.

| model | R²_zero | IC | rank IC | dir. acc. \|y\| > 3 bp | RMSE bp | MAE bp | folds with R²_zero > 0 |
|---|---|---|---|---|---|---|---|
| zero | +0.00000 | n/a | n/a | 0.000 | 9.2849 | 5.4300 | 0/5 |
| ridge_basic | +0.00480 | +0.0696 | +0.1018 | 0.559 | 9.2626 | 5.4042 | 5/5 |
| ridge_ref | +0.00485 | +0.0699 | +0.1021 | 0.559 | 9.2623 | 5.4042 | 5/5 |
| spline_lean1 | +0.00479 | +0.0695 | +0.1020 | 0.559 | 9.2627 | 5.4041 | 5/5 |
| ridge_full | +0.00118 | +0.0581 | +0.0743 | 0.547 | 9.2794 | 5.4314 | 4/5 |
| res_lgbm | +0.00178 | +0.0620 | +0.0981 | 0.558 | 9.2767 | 5.4152 | 4/5 |

R²_zero by fold:

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| zero | +0.00000 | +0.00000 | +0.00000 | +0.00000 | +0.00000 |
| ridge_basic | +0.01000 | +0.01774 | +0.01359 | +0.00886 | +0.00213 |
| ridge_ref | +0.01040 | +0.01766 | +0.01392 | +0.00894 | +0.00213 |
| spline_lean1 | +0.01111 | +0.01688 | +0.01388 | +0.00988 | +0.00191 |
| ridge_full | -0.01444 | +0.01077 | +0.01241 | +0.00858 | +0.00005 |
| res_lgbm | +0.00549 | +0.01806 | +0.01329 | +0.00882 | -0.00163 |

Paired comparisons (squared-error gain, positive = the model is better; the test fixed in DECISIONS.md entry 1: gain > 0 in at least 4 of 5 folds and the 5-minute block-bootstrap 95% interval above zero):

| model | vs | ΔR²_zero | mean gain (bp²) | 95% CI | folds > 0 | improves? |
|---|---|---|---|---|---|---|
| ridge_ref | ridge_basic | +0.00005 | +0.00443 | [-0.00171, +0.01065] | 4/5 | no |
| spline_lean1 | ridge_basic | -0.00001 | -0.00123 | [-0.02992, +0.02772] | 3/5 | no |
| ridge_full | ridge_basic | -0.00362 | -0.31216 | [-0.62789, +0.00295] | 0/5 | no |
| res_lgbm | ridge_basic | -0.00303 | -0.26081 | [-0.80888, +0.31927] | 1/5 | no |
| spline_lean1 | ridge_ref | -0.00007 | -0.00566 | [-0.03407, +0.02201] | 2/5 | no |
| ridge_full | ridge_ref | -0.00367 | -0.31659 | [-0.63132, -0.00344] | 0/5 | no |
| spline_lean1 | ridge_full | +0.00361 | +0.31093 | [-0.00317, +0.62373] | 5/5 | no |
| res_lgbm | ridge_full | +0.00060 | +0.05135 | [-0.40037, +0.55375] | 4/5 | no |

Stage 4, ridge + gamma × residual tree. gamma chosen on the inner validation block (least-squares gamma in brackets); test R²_zero of the tree on ridge's test errors; test R²_zero with gamma forced to 1:

| model | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 |
|---|---|---|---|---|---|
| res_lgbm gamma | 0.75 (+0.67) | 1 (+11.44) | 1 (+1.71) | 1 (+4.60) | 1 (+1.07) |
| res_lgbm rounds | 21 | 2 | 4 | 1 | 51 |
| res_lgbm tree on errors | -0.00672 | +0.00033 | -0.00030 | -0.00004 | -0.00377 |
| res_lgbm gamma = 1 | +0.00335 | +0.01806 | +0.01329 | +0.00882 | -0.00163 |

ridge_basic R²_zero on the training rows, out-of-fold (purged 5-fold) vs in-sample, by fold: +0.0031 / +0.0064; +0.0091 / +0.0121; +0.0118 / +0.0150; +0.0127 / +0.0127; +0.0109 / +0.0146.

Model details by fold:

* zero, fold 1: train 45,563, test 40,533 (0.0 s)
* zero, fold 2: train 86,096, test 48,431 (0.0 s)
* zero, fold 3: train 134,527, test 48,459 (0.0 s)
* zero, fold 4: train 182,986, test 47,595 (0.0 s)
* zero, fold 5: train 230,581, test 46,461 (0.0 s)
* ridge_basic, fold 1: train 45,563, test 40,533, alpha 1 (0.1 s)
* ridge_basic, fold 2: train 86,096, test 48,431, alpha 0 (0.2 s)
* ridge_basic, fold 3: train 134,527, test 48,459, alpha 0.1 (0.3 s)
* ridge_basic, fold 4: train 182,986, test 47,595, alpha 1 (0.3 s)
* ridge_basic, fold 5: train 230,581, test 46,461, alpha 0 (0.4 s)
* ridge_ref, fold 1: train 45,563, test 40,533, alpha 1, 11 features after screening (0.1 s)
* ridge_ref, fold 2: train 86,096, test 48,431, alpha 0, 11 features after screening (0.2 s)
* ridge_ref, fold 3: train 134,527, test 48,459, alpha 0.1, 11 features after screening (0.3 s)
* ridge_ref, fold 4: train 182,986, test 47,595, alpha 1, 11 features after screening (0.4 s)
* ridge_ref, fold 5: train 230,581, test 46,461, alpha 0, 11 features after screening (0.5 s)
* spline_lean1, fold 1: train 45,563, test 40,533, alpha 1, 15 features after screening (0.2 s)
* spline_lean1, fold 2: train 86,096, test 48,431, alpha 0, 15 features after screening (0.3 s)
* spline_lean1, fold 3: train 134,527, test 48,459, alpha 0.1, 15 features after screening (0.4 s)
* spline_lean1, fold 4: train 182,986, test 47,595, alpha 1, 15 features after screening (0.6 s)
* spline_lean1, fold 5: train 230,581, test 46,461, alpha 0, 15 features after screening (0.8 s)
* ridge_full, fold 1: train 45,563, test 40,533, alpha 0.01, 68 features after screening (57.4 s)
* ridge_full, fold 2: train 86,096, test 48,431, alpha 10, 68 features after screening (72.9 s)
* ridge_full, fold 3: train 134,527, test 48,459, alpha 1, 69 features after screening (78.6 s)
* ridge_full, fold 4: train 182,986, test 47,595, alpha 1, 69 features after screening (78.4 s)
* ridge_full, fold 5: train 230,581, test 46,461, alpha 0.01, 69 features after screening (80.0 s)
* res_lgbm, fold 1: train 45,563, test 40,533, alpha 1, chosen {'num_leaves': 16, 'min_data_in_leaf': 500, 'lambda_l2': 1.0}, 21 rounds, gamma 0.75, 67 features after screening (53.9 s)
* res_lgbm, fold 2: train 86,096, test 48,431, alpha 0, chosen {'num_leaves': 4, 'min_data_in_leaf': 500, 'lambda_l2': 1.0}, 2 rounds, gamma 1, 68 features after screening (78.2 s)
* res_lgbm, fold 3: train 134,527, test 48,459, alpha 0.1, chosen {'num_leaves': 16, 'min_data_in_leaf': 500, 'lambda_l2': 1.0}, 4 rounds, gamma 1, 69 features after screening (83.4 s)
* res_lgbm, fold 4: train 182,986, test 47,595, alpha 1, chosen {'num_leaves': 16, 'min_data_in_leaf': 2000, 'lambda_l2': 1.0}, 1 rounds, gamma 1, 69 features after screening (87.7 s)
* res_lgbm, fold 5: train 230,581, test 46,461, alpha 0, chosen {'num_leaves': 4, 'min_data_in_leaf': 500, 'lambda_l2': 1.0}, 51 rounds, gamma 1, 69 features after screening (91.0 s)

Screening (fitted per fold on training rows; dropped features with the reason in the first fold that dropped them):

* basis_z: |rho| 0.995 with basis_dev (dropped in 5/5 folds)
* cancel_ask_perp_5s: |rho| 1.000 with depl_ask_perp_5s (dropped in 5/5 folds)
* cancel_ask_spot_5s: |rho| 0.999 with depl_ask_spot_5s (dropped in 5/5 folds)
* cancel_bid_perp_5s: |rho| 1.000 with depl_bid_perp_5s (dropped in 5/5 folds)
* cancel_bid_spot_5s: |rho| 1.000 with depl_bid_spot_5s (dropped in 5/5 folds)
* flow_perp_5s: |rho| 0.992 with pflow_sdepth_5s (dropped in 5/5 folds)
* flow_spot_5s: |rho| 0.995 with aggr_depth_spot_5s (dropped in 5/5 folds)
* large_net_spot_30s: |rho| 0.966 with flow_spot_30s (dropped in 2/5 folds)
* ofi_spot_5s: |rho| 0.990 with ofi_depth_spot_5s (dropped in 5/5 folds)
* repl_ask_perp_5s: |rho| 0.966 with depl_ask_perp_5s (dropped in 5/5 folds)
* repl_bid_perp_5s: |rho| 0.963 with depl_bid_perp_5s (dropped in 5/5 folds)
* ret_perp_30s: |rho| 0.992 with ret_spot_30s (dropped in 5/5 folds)
* spread_perp: near-constant (mode share 99.6%) (dropped in 5/5 folds)
Enhanced-ridge coefficients with the same sign in every fold that kept the same features (3 folds): 46 of 69.


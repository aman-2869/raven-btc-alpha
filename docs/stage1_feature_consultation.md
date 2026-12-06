# Implemented feature catalogue

This is the current implementation reference. The historical filename is retained
because source comments and dated decision-log entries refer to it. The earlier
consultation draft, proposed neural architectures and superseded descriptive
statistics have been removed. Decisions already taken remain in DECISIONS.md.

## 1. Availability and units

All headline rows use a complete one-second receive-time grid. A rolling sum at t
over w seconds contains events received in (t-w, t]. Price returns are log returns
in basis points; flow and queue quantities are BTC unless a ratio or fixed
transform is specified. The optional 100 ms grid preserves float64 prices.

Depth features use ts_available rather than the receipt of an earlier buffered
diff. Invalid-book markers remain in the state sequence. Five-second depth-flow
windows must be valid throughout. cancel_* names identify unmatched-depletion
proxies, not directly observed cancellations. These interpretation limits and the
historical depth-replay requirement are documented in AUDIT.md.

## 2. Retained baseline

The ten baseline columns in research.features.FEATURES are:

- `qi_spot`
- `qi_perp`
- `ofi_spot_5s`
- `flow_spot_5s`
- `flow_spot_30s`
- `flow_perp_5s`
- `ret_spot_5s`
- `ret_spot_30s`
- `ret_perp_5s`
- `basis_dev`

Queue imbalance is (bid size - ask size)/(bid size + ask size). OFI combines
signed best-level queue replenishment and depletion before grid aggregation.
Signed trade flow is taker-buy BTC minus taker-sell BTC. Past returns use the
current mid and a mid w complete grid seconds earlier. basis_dev is the perp/spot
log basis in bp minus its trailing 300-second mean. The longest lookback is 300 s.
Baseline flow columns use their original units; similarly named extended flow
columns can use the fixed signed-square-root transform instead.

## 3. Extended inventory

The implemented extended inventory contains 104 columns. Only these families are
implemented; abandoned proposals for volatility regimes, Hawkes features and
neural sequence models are not part of the submitted pipeline.

### F1_book (13 columns)

Best-level queue imbalance, total depth, changes in depth/imbalance, quote age, time since an observed mid change or reset, and perp spread. These describe current resting liquidity and quote activity.

`qi_spot`, `qi_perp`, `logd1_spot`, `logd1_perp`, `tmid_spot`, `tmid_perp`, `dqi_spot_5s`, `dqi_perp_5s`, `dlogd1_spot_5s`, `dlogd1_perp_5s`, `age_spot`, `age_perp`, `spread_perp`.

### F2_ofi (9 columns)

Best-level order-flow pressure over 1, 5 and 30 seconds, including positive/negative components and depth/volume-normalised flow. Flow transforms are fixed and causal.

`ofi_spot_1s`, `ofi_spot_5s`, `ofi_spot_30s`, `ofi_depth_spot_5s`, `ofi_pos_spot_5s`, `ofi_neg_spot_5s`, `ofi_perp_1s`, `ofi_perp_5s`, `ofi_per_vol_spot_5s`.

### F2_mlofi (10 columns)

Ten per-level spot OFI sums over five seconds, divided by the trailing average depth per level. Training-only PCA replaces this group with up to two components.

`mlofi_1_5s`, `mlofi_2_5s`, `mlofi_3_5s`, `mlofi_4_5s`, `mlofi_5_5s`, `mlofi_6_5s`, `mlofi_7_5s`, `mlofi_8_5s`, `mlofi_9_5s`, `mlofi_10_5s`.

### F3_trades (17 columns)

Signed taker flow, volume/count imbalance, trade counts, VWAP deviation, depth-normalised aggression, same-side runs, large-trade flow and average size. The large-trade threshold uses the preceding captured hour, not future trades.

`flow_spot_5s`, `flow_spot_30s`, `flow_perp_5s`, `vimb_spot_5s`, `vimb_spot_30s`, `cimb_spot_5s`, `cimb_spot_30s`, `ntr_spot_5s`, `ntr_spot_30s`, `vwapdev_spot_5s`, `vwapdev_spot_30s`, `vimb_perp_5s`, `ntr_perp_5s`, `aggr_depth_spot_5s`, `run_spot`, `large_net_spot_30s`, `avgsize_spot_30s`.

### F4_liquidity (19 columns)

Best-level depletion/replenishment and unmatched-depletion proxies, update counts, depletion imbalance, book/flow disagreement, depth variability and a replenishment-to-volume ratio.

`depl_bid_spot_5s`, `depl_ask_spot_5s`, `repl_bid_spot_5s`, `repl_ask_spot_5s`, `cancel_bid_spot_5s`, `cancel_ask_spot_5s`, `upd_spot_5s`, `deplimb_spot_5s`, `depl_bid_perp_5s`, `depl_ask_perp_5s`, `repl_bid_perp_5s`, `repl_ask_perp_5s`, `cancel_bid_perp_5s`, `cancel_ask_perp_5s`, `upd_perp_5s`, `deplimb_perp_5s`, `disagree_spot`, `logd1_std_spot_30s`, `resil_spot_5s`.

### F5_depth (13 columns)

Three-/ten-level and rank-weighted depth imbalances, best-level depth concentration, book slopes/spans and a depth-weighted fair-price deviation. Inputs are valid reconstructed books at their availability time.

`dimb3_spot`, `dimb10_spot`, `dimbw_spot`, `conc_bid_spot`, `conc_ask_spot`, `fairdev_spot`, `slope_bid_spot`, `slope_ask_spot`, `span_bid_spot`, `span_ask_spot`, `dimb3_perp`, `dimb10_perp`, `fairdev_perp`.

### F6_crossmarket (19 columns)

Spot/perp past returns and lags, changes/deviations in basis, perp flow relative to spot depth, Bybit queue imbalance and returns, relative activity and a 100 ms return correlation.

`ret_spot_1s`, `ret_spot_5s`, `ret_spot_30s`, `ret_perp_1s`, `ret_perp_30s`, `ret_perp_lag1_2`, `ret_perp_lag2_5`, `dbasis_5s`, `basis_dev`, `basis_z`, `pflow_sdepth_5s`, `ofi_perp_lag1_2`, `ofi_perp_lag2_5`, `ret_bybit_spot_5s`, `qi_bybit_spot`, `ret_bybit_perp_5s`, `qi_bybit_perp`, `relint_30s`, `corr_ps_30s`.

### F10_signature (4 columns)

Four second-level antisymmetric path areas over 10/30 seconds: perp/spot log-mid and cumulative depth-normalised spot OFI/spot log-mid. These describe the joint path; their sign alone does not prove a causal lead.

`area_ps_10s`, `area_os_10s`, `area_ps_30s`, `area_os_30s`.

## 4. Fixed transformations

Signed square root is sign(x)*sqrt(abs(x)). Nonnegative counts/volumes can use
log(1+x), and positive depths/spans use logs. These transforms have no fitted
parameters. Exact per-column definitions are in research/features.py; descriptive
family names do not replace those executable definitions.

## 5. Sample eligibility

The baseline requires fresh input history over 300 seconds. Future eligibility
requires only spot BBO freshness through the target horizon. Future optional-feed
outages cannot remove forecasts that were valid when issued. Extended comparisons
use the same eligible timestamps, targets and folds for every compared model.
Missing broad-feature values are handled by training-only preprocessing; baseline
features and target values must be finite. Since 6 Dec, rows are also removed when a
required stream delivered a message more than 1 s after its exchange time anywhere in
the 300 s lookback, or the spot proxy did so in the label window (research/lateness.py).

## 6. Learned preprocessing and screening

During tuning, every learned step fits only on the inner-fitting rows. Refit the
chosen pipeline on the appropriate outer-training rows before outer-test
prediction. Screening drops more than 5% missingness, modal share above 95%, and
greedy absolute Spearman correlation above 0.95. Protected depth-normalised
variables have priority. Up to two PCA components replace the ten MLOFI inputs.
Missing values use training medians; test values never update them. Ridge clips
at its training 0.1%/99.9% quantiles, standardises and fits without an intercept.

## 7. Implemented model search

The final experiment (DECISIONS.md, 4 Dec, amended 6 Dec) compares five candidates:
`ridge_basic`, `ridge_ref` (+ Bybit perp QI), `spline_lean1` (`ridge_ref` plus
sign(x)*max(abs(x) - k, 0) on qi_spot, qi_perp, ofi_spot_5s and basis_dev, with k the
80% quantile of abs(x) in the fitting rows), `ridge_full` and `res_lgbm`. The grids
below describe available code, not a requirement to fit every library. The reference
ridge, the spline and the redundancy study were found on development folds and are
exploratory evidence until the holdout.

Ridge penalties per observation: `0, 0.001, 0.01, 0.1, 1, 10`.

- `lgbm`: 12 configurations; `num_leaves` = [4, 8, 16]; `min_data_in_leaf` = [500, 2000]; `lambda_l2` = [1.0, 10.0].
- `xgb`: 12 configurations; `max_depth` = [2, 3, 4]; `min_child_weight` = [100, 1000]; `reg_lambda` = [1.0, 10.0].
- `cat`: 12 configurations; `depth` = [3, 4, 6]; `l2_leaf_reg` = [3.0, 30.0]; `boosting_type` = ['Ordered', 'Plain'].


Trees start from zero. Learning rate is 0.03; the available code allows up to
2,000 rounds with 100-round early stopping on inner validation. Native XGBoost
prediction explicitly uses the selected stopping round. Residual boosting uses
chronological cross-fitted ridge targets; gamma comes from {0, .25, .5, .75, 1}
on an independent inner-validation anchor. Warm-up rows have no residual targets.

Only the five final candidates were rerun under the corrected protocol; the other
library and residual variants are available code, not reported results.

# Feature diagnostics (descriptive, development data)

Generated 2026-12-06 17:55 UTC by `python -m research.build_features`. No labels are used here apart from counting usable rows.

## Coverage

* Window: 2026-11-30 11:51:36+00:00 to 2026-12-03 21:13:23+00:00; 292,908 grid seconds.
* Build time: 1 s grid 166 s, 100 ms grid 157 s, features 50 s.
* Stale seconds by stream: spot 6,827, spot_trade 6,838, perp 7,034, perp_trade 6,905, bybit_spot 14,963, bybit_perp 14,939.
* Seconds with all best-bid/ask and trade streams fresh: 97.6%; optional best bid/ask feeds fresh: 94.9%; 10-level books fresh: 100.0% (always 100% when not loaded).
* Late seconds (a message received more than 1 s after its exchange time): spot 255, perp_trade 75, perp 181.
* Usable rows (common sample, all inputs fresh and on time): h = 5: 277,472; h = 30: 277,072.

## Unmatched-depletion proxies

Best-level depletion not matched to already received taker trades; not identified cancellation volume:

* spot: depletion 3,609,493 BTC, unmatched depletion 3,569,695 BTC (98.9%); taker volume 170,374 BTC.
* perp: depletion 26,200,299 BTC, unmatched depletion 26,119,865 BTC (99.7%); taker volume 1,429,962 BTC.

## Missingness on usable rows

0 of 81 features have any missing values on usable rows.

## Near-constant features

spread_perp (share of the modal value 99.3%)

## Highly correlated pairs (|Spearman ρ| > 0.9, usable rows)

Screening step 2 will apply |ρ| > 0.95 inside each training fold; this is the full-sample picture.

| feature A | feature B | ρ |
|---|---|---|
| depl_ask_perp_5s | cancel_ask_perp_5s | +1.000 |
| depl_bid_perp_5s | cancel_bid_perp_5s | +1.000 |
| depl_bid_spot_5s | cancel_bid_spot_5s | +1.000 |
| depl_ask_spot_5s | cancel_ask_spot_5s | +1.000 |
| flow_spot_5s | aggr_depth_spot_5s | +0.993 |
| ret_spot_30s | ret_perp_30s | +0.992 |
| flow_perp_5s | pflow_sdepth_5s | +0.992 |
| basis_dev | basis_z | +0.988 |
| ofi_spot_5s | ofi_depth_spot_5s | +0.987 |
| depl_bid_perp_5s | repl_bid_perp_5s | +0.962 |
| repl_bid_perp_5s | cancel_bid_perp_5s | +0.962 |
| ofi_pos_spot_5s | repl_bid_spot_5s | +0.962 |
| depl_ask_perp_5s | repl_ask_perp_5s | +0.962 |
| repl_ask_perp_5s | cancel_ask_perp_5s | +0.961 |
| ofi_neg_spot_5s | repl_ask_spot_5s | -0.953 |
| flow_spot_30s | large_net_spot_30s | +0.953 |
| ret_bybit_spot_5s | ret_bybit_perp_5s | +0.949 |
| ret_spot_5s | ret_bybit_spot_5s | +0.940 |
| ret_spot_5s | ret_bybit_perp_5s | +0.919 |
| ntr_perp_5s | upd_perp_5s | +0.904 |

## Summary statistics (usable rows)

| feature | family | mean | std | p1 | p50 | p99 |
|---|---|---|---|---|---|---|
| qi_spot | F1_book | -0.01096 | 0.7023 | -0.9995 | -0.02979 | 0.9994 |
| qi_perp | F1_book | -0.0006989 | 0.5866 | -0.9935 | -0.0003007 | 0.9939 |
| logd1_spot | F1_book | 1.611 | 0.6536 | -0.4929 | 1.739 | 2.57 |
| logd1_perp | F1_book | 2.059 | 0.5281 | 0.6038 | 2.093 | 3.171 |
| tmid_spot | F1_book | 1.013 | 0.8366 | 0.002646 | 0.8321 | 3.217 |
| tmid_perp | F1_book | 0.8635 | 0.7485 | 0.001414 | 0.6763 | 2.929 |
| dqi_spot_5s | F1_book | 5.937e-05 | 0.8755 | -1.906 | 0.0004704 | 1.907 |
| dqi_perp_5s | F1_book | -6.124e-05 | 0.7796 | -1.756 | 0.00105 | 1.753 |
| dlogd1_spot_5s | F1_book | 2.581e-05 | 0.6584 | -1.773 | -0.002246 | 1.772 |
| dlogd1_perp_5s | F1_book | -5.927e-05 | 0.5583 | -1.395 | -0.0061 | 1.408 |
| age_spot | F1_book | 2.726 | 1.455 | 0.07881 | 2.613 | 5.961 |
| age_perp | F1_book | 2.209 | 1.278 | 0.01587 | 2.181 | 5.18 |
| spread_perp | F1_book | 0.01227 | 0.1751 | 0 | 0 | 0 |
| ofi_spot_1s | F2_ofi | 0.1099 | 3.788 | -9.174 | 0.07331 | 9.612 |
| ofi_spot_5s | F2_ofi | 0.3659 | 6.828 | -14.07 | 0.6018 | 15.13 |
| ofi_spot_30s | F2_ofi | 1.403 | 12.26 | -23.84 | 3.854 | 27.42 |
| ofi_depth_spot_5s | F2_ofi | 1.308 | 55.9 | -54.31 | 0.06186 | 64.29 |
| ofi_pos_spot_5s | F2_ofi | 8.713 | 5.402 | 1.602 | 7.382 | 26.32 |
| ofi_neg_spot_5s | F2_ofi | -8.547 | 5.256 | -25.86 | -7.291 | -1.598 |
| ofi_perp_1s | F2_ofi | -0.04093 | 6.911 | -16.61 | -0.1449 | 16.82 |
| ofi_perp_5s | F2_ofi | -0.08959 | 12.33 | -25 | -0.5912 | 25.17 |
| ofi_per_vol_spot_5s | F2_ofi | 1.057 | 166.7 | -538.3 | 0.9042 | 522.9 |
| flow_spot_5s | F3_trades | 0.1211 | 1.235 | -3.438 | 0.1805 | 3.184 |
| flow_spot_30s | F3_trades | 0.3323 | 2.349 | -6.503 | 0.761 | 5.662 |
| flow_perp_5s | F3_trades | -0.1006 | 3.191 | -8.809 | -0.2898 | 8.431 |
| vimb_spot_5s | F3_trades | 0.1392 | 0.7192 | -0.9997 | 0.2439 | 1 |
| vimb_spot_30s | F3_trades | 0.09796 | 0.4771 | -0.9317 | 0.1179 | 0.972 |
| cimb_spot_5s | F3_trades | 0.1262 | 0.6415 | -0.9767 | 0.1864 | 1 |
| cimb_spot_30s | F3_trades | 0.09809 | 0.4198 | -0.7944 | 0.08324 | 0.9272 |
| ntr_spot_5s | F3_trades | 4.018 | 1.362 | 1.099 | 4.127 | 6.731 |
| ntr_spot_30s | F3_trades | 6.093 | 0.9873 | 4.007 | 5.961 | 8.398 |
| vwapdev_spot_5s | F3_trades | -0.0192 | 2.049 | -6.534 | 0.0004654 | 6.123 |
| vwapdev_spot_30s | F3_trades | -0.001537 | 4.898 | -15.45 | 0.0007663 | 13.92 |
| vimb_perp_5s | F3_trades | -0.01352 | 0.5801 | -0.9833 | -0.02592 | 0.9866 |
| ntr_perp_5s | F3_trades | 4.667 | 1.283 | 2.197 | 4.595 | 7.624 |
| aggr_depth_spot_5s | F3_trades | -0.06309 | 12.89 | -3.28 | 0.00568 | 3.221 |
| run_spot | F3_trades | 0.9715 | 3.602 | -8 | 1 | 10.82 |
| large_net_spot_30s | F3_trades | 0.2768 | 2.231 | -6.264 | 0.6222 | 5.499 |
| avgsize_spot_30s | F3_trades | -4.114 | 0.6175 | -5.497 | -4.113 | -2.528 |
| depl_bid_spot_5s | F4_liquidity | 2.925 | 1.068 | 0.4565 | 2.888 | 5.407 |
| depl_ask_spot_5s | F4_liquidity | 2.912 | 1.022 | 0.4387 | 2.889 | 5.315 |
| repl_bid_spot_5s | F4_liquidity | 3.461 | 1.404 | 0.4572 | 3.535 | 6.294 |
| repl_ask_spot_5s | F4_liquidity | 3.416 | 1.355 | 0.4211 | 3.474 | 6.208 |
| cancel_bid_spot_5s | F4_liquidity | 2.915 | 1.068 | 0.4419 | 2.88 | 5.397 |
| cancel_ask_spot_5s | F4_liquidity | 2.899 | 1.023 | 0.4207 | 2.879 | 5.303 |
| upd_spot_5s | F4_liquidity | 6.996 | 0.85 | 4.779 | 7.011 | 8.683 |
| deplimb_spot_5s | F4_liquidity | -0.4611 | 40.57 | -33.96 | -0.04041 | 27.73 |
| depl_bid_perp_5s | F4_liquidity | 4.877 | 1.161 | 1.886 | 5.001 | 7.091 |
| depl_ask_perp_5s | F4_liquidity | 4.876 | 1.17 | 1.83 | 5.021 | 7.035 |
| repl_bid_perp_5s | F4_liquidity | 5.216 | 1.392 | 1.709 | 5.511 | 7.531 |
| repl_ask_perp_5s | F4_liquidity | 5.222 | 1.396 | 1.683 | 5.526 | 7.482 |
| cancel_bid_perp_5s | F4_liquidity | 4.872 | 1.163 | 1.872 | 4.997 | 7.09 |
| cancel_ask_perp_5s | F4_liquidity | 4.871 | 1.173 | 1.816 | 5.017 | 7.034 |
| upd_perp_5s | F4_liquidity | 8.071 | 0.8744 | 5.687 | 8.118 | 9.69 |
| deplimb_perp_5s | F4_liquidity | 0.05986 | 34.99 | -102.5 | 0.0522 | 99.37 |
| disagree_spot | F4_liquidity | -0.1523 | 0.484 | -0.9803 | -0.1285 | 0.8841 |
| logd1_std_spot_30s | F4_liquidity | 0.4055 | 0.2379 | 0.1315 | 0.3438 | 1.262 |
| resil_spot_5s | F4_liquidity | 4.724 | 1.201 | 1.91 | 4.656 | 7.71 |
| ret_spot_1s | F6_crossmarket | -0.005086 | 1.514 | -4.819 | 0 | 4.803 |
| ret_spot_5s | F6_crossmarket | -0.02501 | 3.587 | -11.13 | 0 | 11.27 |
| ret_spot_30s | F6_crossmarket | -0.1539 | 8.863 | -25.97 | -0.0486 | 27.77 |
| ret_perp_1s | F6_crossmarket | -0.005081 | 1.562 | -4.878 | 0 | 4.824 |
| ret_perp_30s | F6_crossmarket | -0.154 | 9.053 | -26.16 | -0.05093 | 28.09 |
| ret_perp_lag1_2 | F6_crossmarket | -0.005003 | 1.562 | -4.878 | 0 | 4.824 |
| ret_perp_lag2_5 | F6_crossmarket | -0.01489 | 2.824 | -8.636 | 0 | 8.737 |
| dbasis_5s | F6_crossmarket | 2.98e-05 | 0.7404 | -1.44 | 0 | 1.453 |
| basis_dev | F6_crossmarket | -0.0002462 | 0.8622 | -1.261 | 0.002923 | 1.268 |
| basis_z | F6_crossmarket | -0.0007539 | 1.06 | -2.482 | 0.006628 | 2.442 |
| pflow_sdepth_5s | F6_crossmarket | -0.2624 | 80.68 | -24.05 | -0.01322 | 21.82 |
| ofi_perp_lag1_2 | F6_crossmarket | -0.04058 | 6.911 | -16.61 | -0.1449 | 16.82 |
| ofi_perp_lag2_5 | F6_crossmarket | -0.07687 | 10.36 | -21.97 | -0.3847 | 22.17 |
| ret_bybit_spot_5s | F6_crossmarket | -0.02693 | 3.619 | -11.16 | 0 | 11.31 |
| qi_bybit_spot | F6_crossmarket | 0.006316 | 0.5215 | -0.9731 | 0 | 0.9738 |
| ret_bybit_perp_5s | F6_crossmarket | -0.02688 | 3.735 | -11.38 | 0 | 11.55 |
| qi_bybit_perp | F6_crossmarket | 0.002158 | 0.6912 | -0.9991 | 0 | 0.999 |
| relint_30s | F6_crossmarket | 0.5495 | 0.3741 | -0.8126 | 0.5816 | 1.272 |
| corr_ps_30s | F6_crossmarket | 0.6406 | 0.1833 | 0.00252 | 0.674 | 0.9237 |
| area_ps_10s | F10_signature | 1.156 | 12.91 | -9.376 | 0.446 | 16.24 |
| area_os_10s | F10_signature | 1.606 | 217.1 | -270.9 | 1.11 | 240.3 |
| area_ps_30s | F10_signature | 3.742 | 35.28 | -15.98 | 1.93 | 41.51 |
| area_os_30s | F10_signature | -2.743 | 819.6 | -1301 | 6.187 | 880.7 |

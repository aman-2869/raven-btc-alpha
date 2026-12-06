# Final holdout evaluation (run once)

Generated 2026-12-06T19:01 UTC by `python -m research.final`.

Capture 2026-11-30 11:51:36+00:00 to 2026-12-04 17:33:50+00:00; holdout from 2026-12-03 21:13:23.200000+00:00. Specification sha256 `6e5217b9b81d4276`. Selection rule, fixed on development data: Per horizon, start from ridge_basic. For each later candidate in the order ridge_basic < ridge_ref < spline_lean1 < ridge_full < res_lgbm, switch to it if it improves on the current choice: paired squared-error gain > 0 in at least 4 of the 5 development folds and the gap-aware 5-minute block-bootstrap 95% interval above zero.

## h = 5 s

Trained on 277,472 development rows (labels end before 2026-12-03 21:13:24+00:00); 69,058 test rows from 2026-12-03 21:13:24+00:00 to 2026-12-04 17:33:44+00:00, in 4 equal-time segments (rows: 1: 17,107, 2: 17,333, 3: 17,331, 4: 17,287).

| model | R²_zero | IC | dir. acc. \|y\| > 0.5 bp | dir. acc. \|y\| > 1 bp | dir. acc. \|y\| > 2 bp | RMSE bp | R²_zero by segment |
|---|---|---|---|---|---|---|---|
| ridge_basic | +0.01394 | +0.1183 | 0.560 (n 60,351) | 0.563 (n 53,468) | 0.573 (n 40,410) | 5.0353 | +0.0149, +0.0176, +0.0112, +0.0133 |
| ridge_ref | +0.01417 | +0.1193 | 0.561 (n 60,351) | 0.565 (n 53,468) | 0.574 (n 40,410) | 5.0347 | +0.0153, +0.0181, +0.0115, +0.0132 |
| **spline_lean1** (selected) | +0.01399 | +0.1187 | 0.560 (n 60,351) | 0.564 (n 53,468) | 0.573 (n 40,410) | 5.0351 | +0.0147, +0.0182, +0.0116, +0.0129 |
| ridge_full | +0.01440 | +0.1202 | 0.558 (n 60,351) | 0.562 (n 53,468) | 0.572 (n 40,410) | 5.0341 | +0.0156, +0.0184, +0.0106, +0.0145 |
| res_lgbm | +0.01331 | +0.1174 | 0.561 (n 60,351) | 0.564 (n 53,468) | 0.573 (n 40,410) | 5.0369 | +0.0134, +0.0174, +0.0107, +0.0131 |

Zero forecast RMSE 5.0707 bp.

Paired squared-error gain against the baseline (positive = better than ridge_basic), with a gap-aware 5-minute block-bootstrap 95% interval resampled within segments:

| model | ΔR²_zero | 95% CI of mean gain (bp²) | segments > 0 |
|---|---|---|---|
| ridge_ref | +0.00022 | [-0.00276, +0.01476] | 3/4 |
| spline_lean1 | +0.00005 | [-0.01724, +0.01998] | 2/4 |
| ridge_full | +0.00046 | [-0.03423, +0.06090] | 3/4 |
| res_lgbm | -0.00064 | [-0.06036, +0.02738] | 0/4 |

Fitted choices: ridge_basic: alpha 0.01, 10 features; ridge_ref: alpha 0.01, 11 features; spline_lean1: alpha 0.01, 15 features; ridge_full: alpha 0.0, 65 features; res_lgbm: alpha 0.01, gamma 0.75, 65 features

## h = 30 s

Trained on 277,072 development rows (labels end before 2026-12-03 21:13:24+00:00); 68,908 test rows from 2026-12-03 21:13:24+00:00 to 2026-12-04 17:33:19+00:00, in 4 equal-time segments (rows: 1: 17,076, 2: 17,277, 3: 17,324, 4: 17,231).

| model | R²_zero | IC | dir. acc. \|y\| > 1 bp | dir. acc. \|y\| > 3 bp | dir. acc. \|y\| > 5 bp | RMSE bp | R²_zero by segment |
|---|---|---|---|---|---|---|---|
| **ridge_basic** (selected) | +0.00415 | +0.0647 | 0.521 (n 63,441) | 0.525 (n 52,523) | 0.531 (n 42,379) | 12.6014 | +0.0120, -0.0024, +0.0046, +0.0006 |
| ridge_ref | +0.00424 | +0.0654 | 0.521 (n 63,441) | 0.526 (n 52,523) | 0.531 (n 42,379) | 12.6009 | +0.0122, -0.0025, +0.0048, +0.0006 |
| spline_lean1 | +0.00394 | +0.0635 | 0.521 (n 63,441) | 0.526 (n 52,523) | 0.532 (n 42,379) | 12.6028 | +0.0118, -0.0031, +0.0041, +0.0009 |
| ridge_full | +0.00383 | +0.0619 | 0.522 (n 63,441) | 0.526 (n 52,523) | 0.531 (n 42,379) | 12.6035 | +0.0053, -0.0001, +0.0046, +0.0044 |
| res_lgbm | +0.00516 | +0.0713 | 0.522 (n 63,441) | 0.527 (n 52,523) | 0.533 (n 42,379) | 12.5950 | +0.0154, -0.0026, +0.0051, +0.0008 |

Zero forecast RMSE 12.6277 bp.

Paired squared-error gain against the baseline (positive = better than ridge_basic), with a gap-aware 5-minute block-bootstrap 95% interval resampled within segments:

| model | ΔR²_zero | 95% CI of mean gain (bp²) | segments > 0 |
|---|---|---|---|
| ridge_ref | +0.00009 | [-0.00110, +0.02984] | 2/4 |
| spline_lean1 | -0.00022 | [-0.09076, +0.01854] | 1/4 |
| ridge_full | -0.00033 | [-0.60054, +0.44047] | 2/4 |
| res_lgbm | +0.00101 | [-0.08198, +0.51325] | 3/4 |

Fitted choices: ridge_basic: alpha 0.1, 10 features; ridge_ref: alpha 0.1, 11 features; spline_lean1: alpha 0.1, 15 features; ridge_full: alpha 1.0, 66 features; res_lgbm: alpha 0.1, gamma 1.0, 65 features


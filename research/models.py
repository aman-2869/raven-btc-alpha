"""Ridge baseline, fitted inside training folds only.

Everything that learns from data, winsorisation bounds, means, standard
deviations and coefficients, is fitted on the training rows passed to ``fit``
and then applied unchanged to test rows.

There is no intercept. Features are centred on the training mean, so the
forecast is zero when the features are at their training average. Fitting an
intercept would add the training period's average return (its drift) to every
forecast. Over a day or two that drift is noise, and the brief's R² is measured
against a zero forecast, not the sample mean.

Ridge in closed form: beta = (Z'Z + alpha * n * I)^-1 Z'y on standardised
features Z, so alpha is a penalty per observation, comparable across fold sizes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

WINSOR_Q = 0.001  # clip each feature at its training 0.1% / 99.9% quantiles


def ridge_solve(Z: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """beta = (Z'Z + alpha * n * I)^-1 Z'y, with no preprocessing of Z."""
    if alpha < 0 or not np.isfinite(alpha):
        raise ValueError("alpha must be finite and non-negative")
    if alpha == 0:
        # Normal equations are singular for constant or linearly dependent inputs.
        return np.linalg.lstsq(Z, y, rcond=None)[0]
    n, k = Z.shape
    return np.linalg.solve(Z.T @ Z + alpha * n * np.eye(k), Z.T @ y)


@dataclass
class Ridge:
    alpha: float = 1e-3
    q: float = WINSOR_Q  # 0 turns winsorisation off
    lo_: np.ndarray = field(default=None, repr=False)
    hi_: np.ndarray = field(default=None, repr=False)
    mean_: np.ndarray = field(default=None, repr=False)
    std_: np.ndarray = field(default=None, repr=False)
    coef_: np.ndarray = field(default=None, repr=False)

    def _z(self, X: np.ndarray) -> np.ndarray:
        return (np.clip(X, self.lo_, self.hi_) - self.mean_) / self.std_

    def _prep_fit(self, X: np.ndarray) -> np.ndarray:
        """Fit the clipping bounds, means and standard deviations on X; return the standardised X."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not len(X) or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError("ridge requires a nonempty, finite two-dimensional feature matrix")
        if not 0 <= self.q < 0.5:
            raise ValueError("winsorisation q must be in [0, 0.5)")
        if self.q > 0:
            self.lo_ = np.quantile(X, self.q, axis=0)
            self.hi_ = np.quantile(X, 1 - self.q, axis=0)
        else:  # no clipping, not even of later rows at the training range
            self.lo_, self.hi_ = np.full(X.shape[1], -np.inf), np.full(X.shape[1], np.inf)
        Xc = np.clip(X, self.lo_, self.hi_)
        self.mean_ = Xc.mean(axis=0)
        sd = Xc.std(axis=0)
        self.std_ = np.where(sd > 0, sd, 1.0)
        return (Xc - self.mean_) / self.std_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Ridge":
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(X) or not np.isfinite(y).all():
            raise ValueError("target must be finite and match the feature rows")
        Z = self._prep_fit(X)
        self.coef_ = ridge_solve(Z, y, self.alpha)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._z(np.asarray(X, dtype=float)) @ self.coef_


PCA_TOL = 1e-10  # a component counts as nonzero if its singular value is above PCA_TOL * the largest


@dataclass
class PCARidge(Ridge):
    """Ridge on principal-component scores of the clipped and standardised features (research/redundancy.py).

    Same clipping and z-scoring as Ridge, fitted on the training rows; then S = Z V_k, with V from the SVD of the
    training Z. The scores are not whitened, clipped or rescaled, and the ridge on S uses the same alpha * n * I.
    With every nonzero component kept, V is a rotation and the predictions equal Ridge's (apart from rounding).
    ``k=None`` keeps every nonzero component. ``beta_`` is the implied coefficient vector on the standardised
    features (V_k @ coef_).
    """
    k: int | None = None
    V_: np.ndarray = field(default=None, repr=False)
    s_: np.ndarray = field(default=None, repr=False)
    beta_: np.ndarray = field(default=None, repr=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PCARidge":
        Z = self._prep_fit(X)
        _, s, vt = np.linalg.svd(Z, full_matrices=False)
        nz = int((s > PCA_TOL * s[0]).sum())
        k = nz if self.k is None else min(self.k, nz)
        V = vt[:k].T
        V = V * np.where(V.sum(axis=0) < 0, -1.0, 1.0)  # sign convention, for the reports only
        self.V_, self.s_ = V, s
        self.coef_ = ridge_solve(Z @ V, np.asarray(y, dtype=float), self.alpha)
        self.beta_ = V @ self.coef_
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        return self._z(np.asarray(X, dtype=float)) @ self.V_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.scores(X) @ self.coef_


# ---------------------------------------------------------------------------------------------
# Gradient-boosted trees (M2 LightGBM, M3 XGBoost, M4 CatBoost), one interface for all three.
#
# * The boosting starts from 0, not from the training mean (LightGBM boost_from_average=False,
#   XGBoost base_score=0, CatBoost boost_from_average=False). This is the same reason ridge has
#   no intercept: the training period's average return is drift, not signal.
# * fit(): trains on the inner-fit rows with early stopping on the inner-validation rows, and
#   records the best number of rounds. refit(): retrains on all training rows with that many
#   rounds and no early stopping, so the outer test block is never used.
# ---------------------------------------------------------------------------------------------

THREADS = 8  # leave cores for the live collectors
MAX_ROUNDS = 2000
EARLY_STOP = 100

TREE_GRIDS = {  # docs/stage1_feature_consultation.md §7, approved 2 Dec
    "lgbm": [dict(num_leaves=nl, min_data_in_leaf=md, lambda_l2=l2)
             for nl in (4, 8, 16) for md in (500, 2000) for l2 in (1.0, 10.0)],
    "xgb": [dict(max_depth=d, min_child_weight=mcw, reg_lambda=l2)
            for d in (2, 3, 4) for mcw in (100, 1000) for l2 in (1.0, 10.0)],
    "cat": [dict(depth=d, l2_leaf_reg=l2, boosting_type=bt)
            for d in (3, 4, 6) for l2 in (3.0, 30.0) for bt in ("Plain", "Ordered")],
}


@dataclass
class Tree:
    lib: str
    params: dict
    best_rounds_: int = 0
    model_: object = field(default=None, repr=False)

    def _train(self, X, y, rounds, Xv=None, yv=None):
        if self.lib == "lgbm":
            import lightgbm as lgb
            p = dict(objective="regression", learning_rate=0.03, feature_fraction=0.7, bagging_fraction=0.7,
                     bagging_freq=1, boost_from_average=False, num_threads=THREADS, verbose=-1, seed=0,
                     **self.params)
            valid = [lgb.Dataset(Xv, yv)] if Xv is not None else []
            cb = [lgb.early_stopping(EARLY_STOP, verbose=False)] if Xv is not None else []
            m = lgb.train(p, lgb.Dataset(X, y), rounds, valid_sets=valid, callbacks=cb)
            return m, (m.best_iteration or rounds)
        if self.lib == "xgb":
            import xgboost as xgb
            p = dict(objective="reg:squarederror", tree_method="hist", eta=0.03, subsample=0.7,
                     colsample_bytree=0.7, base_score=0.0, nthread=THREADS, seed=0, **self.params)
            ev = [(xgb.DMatrix(Xv, yv), "val")] if Xv is not None else []
            m = xgb.train(p, xgb.DMatrix(X, y), rounds, evals=ev,
                          early_stopping_rounds=EARLY_STOP if Xv is not None else None, verbose_eval=False)
            return m, ((m.best_iteration + 1) if Xv is not None else rounds)
        if self.lib == "cat":
            from catboost import CatBoostRegressor
            m = CatBoostRegressor(loss_function="RMSE", learning_rate=0.03, iterations=rounds,
                                  boost_from_average=False, thread_count=THREADS, random_seed=0, verbose=0,
                                  allow_writing_files=False, **self.params)
            if Xv is not None:
                m.fit(X, y, eval_set=(Xv, yv), early_stopping_rounds=EARLY_STOP, use_best_model=True)
                return m, m.get_best_iteration() + 1
            m.fit(X, y)
            return m, rounds
        raise ValueError(self.lib)

    def fit(self, X, y, Xv, yv) -> "Tree":
        self.model_, self.best_rounds_ = self._train(X, y, MAX_ROUNDS, Xv, yv)
        return self

    def refit(self, X, y) -> "Tree":
        self.model_, _ = self._train(X, y, max(self.best_rounds_, 1))
        return self

    def predict(self, X) -> np.ndarray:
        if self.lib == "xgb":
            import xgboost as xgb
            # Native Booster.predict uses every tree unless the range is explicit.
            return self.model_.predict(xgb.DMatrix(X), iteration_range=(0, self.best_rounds_))
        return np.asarray(self.model_.predict(X))

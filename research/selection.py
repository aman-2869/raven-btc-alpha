"""Feature screening (selection step 2, DECISIONS.md 2 Dec), fitted inside each training fold.

Screening is unsupervised: it uses the training rows' features, never the target,
so it cannot select on noise in the labels. Rules, in order:

1. Drop a feature with more than ``MAX_MISSING`` missing values on the training rows.
2. Drop a near-constant feature: its most common value covers more than ``MAX_MODE_SHARE`` of the rows.
3. Greedy correlation screen. Walk the features in priority order and keep a feature
   only if its |Spearman ρ| with every feature already kept is at most ``MAX_RHO``.
   Priority is: the hypothesis variables first (``PROTECTED``: the depth-normalised flows
   that H1 is about), then the catalogue order, so the more basic member of a duplicate
   pair is kept.

The 10 per-level OFI columns are not screened one by one. They are replaced by their
first ``MLOFI_PCS`` principal components, fitted on the training rows (``GroupPCA``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from research import features as F

MAX_MISSING = 0.05
MAX_MODE_SHARE = 0.95
MAX_RHO = 0.95
MLOFI_PCS = 2
SCREEN_ROWS = 50_000  # Spearman correlations on an evenly spaced subsample of the training rows
PROTECTED = ["ofi_depth_spot_5s", "aggr_depth_spot_5s", "pflow_sdepth_5s"]


@dataclass
class GroupPCA:
    """PCA of a column group (standardised on the training rows), replacing the group by its first k components."""
    cols: list[str]
    k: int = MLOFI_PCS
    prefix: str = "mlofi_pc"
    mean_: np.ndarray = field(default=None, repr=False)
    std_: np.ndarray = field(default=None, repr=False)
    comp_: np.ndarray = field(default=None, repr=False)
    explained_: np.ndarray = field(default=None, repr=False)
    fill_: pd.Series | None = field(default=None, repr=False)

    def fit(self, X: pd.DataFrame) -> "GroupPCA":
        clean = X[self.cols].replace([np.inf, -np.inf], np.nan)
        self.fill_ = clean.median().fillna(0.0)
        Z = clean.fillna(self.fill_).to_numpy(float)
        self.mean_, self.std_ = Z.mean(0), Z.std(0)
        self.std_[self.std_ == 0] = 1.0
        Z = (Z - self.mean_) / self.std_
        _, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        self.k = min(self.k, len(vt))
        self.comp_ = vt[: self.k]
        # A zero-sum loading is a valid contrast, not a zero component.
        self.comp_ *= np.where(self.comp_.sum(axis=1, keepdims=True) < 0, -1.0, 1.0)
        total = (s ** 2).sum()
        self.explained_ = (s ** 2 / total if total > 0 else np.zeros_like(s))[: self.k]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        clean = X[self.cols].replace([np.inf, -np.inf], np.nan).fillna(self.fill_)
        Z = (clean.to_numpy(float) - self.mean_) / self.std_
        pcs = pd.DataFrame(Z @ self.comp_.T, index=X.index, columns=[f"{self.prefix}{i + 1}" for i in range(self.k)])
        return pd.concat([X.drop(columns=self.cols), pcs], axis=1)


@dataclass
class Screen:
    """Fit on training rows; ``kept`` is the final column list (after the PCA replacement)."""
    features: list[str]
    kept: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)  # feature -> reason
    pca: GroupPCA | None = None
    fill_: pd.Series | None = field(default=None, repr=False)

    def fit(self, X: pd.DataFrame) -> "Screen":
        self.kept, self.dropped, self.pca = [], {}, None
        X = X[self.features].replace([np.inf, -np.inf], np.nan)
        mlofi = [c for c in self.features if c in F.MLOFI]
        if mlofi:
            self.pca = GroupPCA(mlofi).fit(X)
            X = self.pca.transform(X[self.features])
        cand = [c for c in X.columns if c in self.features or c.startswith("mlofi_pc")]
        order = [c for c in PROTECTED if c in cand] + [c for c in cand if c not in PROTECTED]
        sub = X.iloc[np.linspace(0, len(X) - 1, min(len(X), SCREEN_ROWS)).astype(int)]
        keep = []
        for c in order:
            col = sub[c]
            if X[c].isna().mean() > MAX_MISSING:
                self.dropped[c] = f"missing {X[c].isna().mean():.1%}"
                continue
            mode = col.value_counts(normalize=True)
            if len(mode) == 0 or mode.iloc[0] > MAX_MODE_SHARE:
                self.dropped[c] = f"near-constant (mode share {mode.iloc[0] if len(mode) else 1:.1%})"
                continue
            if keep:
                rho = sub[keep].corrwith(col, method="spearman").abs()
                if rho.max() > MAX_RHO:
                    self.dropped[c] = f"|rho| {rho.max():.3f} with {rho.idxmax()}"
                    continue
            keep.append(c)
        self.kept = keep
        if not keep:
            raise ValueError("screen removed every feature")
        self.fill_ = X[keep].median().fillna(0.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.pca is not None:
            X = self.pca.transform(X[self.features])
        return X[self.kept].replace([np.inf, -np.inf], np.nan).fillna(self.fill_)

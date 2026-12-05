"""Redundancy study: does a less redundant representation of the features help ridge? (DECISIONS.md, 3 Dec)

    python -m research.redundancy diagnose            # training-row diagnostics for every outer fold
    python -m research.redundancy run                 # every arm, both horizons
    python -m research.redundancy run --arm B1 --h 5  # one arm (needs B0 / F0 already run for the common alpha)
    python -m research.redundancy report              # reports/redundancy.md|json

Ridge only: no trees and no residual models, so the effect of the representation is seen directly. Every arm
uses the same rows, labels, outer folds, purge rules and inner split as Stage 3 (research/tabular.py).

Arms (DECISIONS.md, 3 Dec):

* Baseline, the 10 basic columns:
  * B0, the existing basic ridge;
  * B1, a compact set (one option per group from B1_GROUPS, all 48 combinations tried jointly with alpha);
  * B2, PCA with all components (check: must equal B0);
  * B3, PCA with k components;
  * BE10, a full-span re-parameterisation (secondary).
* Broad inventory:
  * F0, enhanced ridge with the screen refitted inside the inner split;
  * F1, a compact set (F1_GROUPS, one coordinate pass);
  * F2, PCA with all components (check: must equal F0);
  * F3, PCA with k components;
  * secondary: Fdir (F0 without DIRECTIONLESS features), Fnoscreen (all 104, no screen) and F0ext (wider alpha
    grid).
* Exploratory only, snooped: R0 = the reference ridge, R1 = B1 + qi_bybit_perp.

Fitting protocol: while tuning, every learned step (screen, multilevel-OFI PCA, clipping, standardising, PCA
rotation) is fitted on the inner-fit rows and scored on the purged inner-validation rows. The chosen configuration
is then refitted end to end on the whole outer training block and predicts the test block.

Outputs: data/derived/oof_redundancy/<arm>_h<h>.parquet|json and diagnostics_h<h>.json. The Stage 3 outputs are
not touched. The frozen holdout cannot be read: the features come from research.build_features.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product

import numpy as np
import pandas as pd

from research import evaluate as E
from research import features as F
from research import artifacts as A
from research.models import PCA_TOL, PCARidge, Ridge, ridge_solve
from research.selection import GroupPCA, Screen
from research.tabular import ALPHAS, N_BLOCKS, OOF, load, latest_features
from research.validation import inner_split, walk_forward

OUT = OOF.parent / "oof_redundancy"
REPORT = OOF.parents[2] / "reports" / "redundancy"
ALPHAS_EXT = ALPHAS + (30.0, 100.0)
N_PRIMARY = 8
LEVEL = 1 - 0.05 / N_PRIMARY  # Bonferroni over the 8 primary tests
DELTA = {5: 0.0010, 30: 0.0005}  # equivalence margins in R² units (0.10 and 0.05 points)
COEF_BOOT = 200
BOOT_BLOCK = 300
F3_KS = (2, 4, 6, 8, 10, 15, 20, 30, 40, 60)

# Unchanged when bid and ask are swapped and the price path is mirrored (DECISIONS.md, 3 Dec).
DIRECTIONLESS = ["logd1_spot", "logd1_perp", "tmid_spot", "tmid_perp", "dlogd1_spot_5s", "dlogd1_perp_5s",
                 "age_spot", "age_perp", "spread_perp", "ntr_spot_5s", "ntr_spot_30s", "ntr_perp_5s",
                 "avgsize_spot_30s", "upd_spot_5s", "upd_perp_5s", "logd1_std_spot_30s", "resil_spot_5s",
                 "relint_30s", "corr_ps_30s", "disagree_spot", "area_ps_10s", "area_os_10s", "area_ps_30s",
                 "area_os_30s"]

# Derived baseline columns, as linear combinations of the 10 basic columns (raw units).
LIN = {c: {c: 1.0} for c in F.FEATURES} | {
    "dbasis_5s": {"ret_perp_5s": 1.0, "ret_spot_5s": -1.0},
    "ret_spot_5_30": {"ret_spot_30s": 1.0, "ret_spot_5s": -1.0},
    "flow_spot_5_30": {"flow_spot_30s": 1.0, "flow_spot_5s": -1.0},
    "qi_avg": {"qi_spot": 0.5, "qi_perp": 0.5},
    "qi_bybit_perp": {"qi_bybit_perp": 1.0},
}

B1_GROUPS = {  # fixed in DECISIONS.md, 3 Dec; one option per group
    "queue": {"a": ["qi_spot", "qi_perp"], "b": ["qi_avg"], "c": ["qi_spot"]},
    "spot_flow": {"a": ["ofi_spot_5s"], "b": ["flow_spot_5s"], "c": ["ofi_spot_5s", "flow_spot_5s"],
                  "d": ["flow_spot_5s", "flow_spot_5_30"]},
    "perp_flow": {"fixed": ["flow_perp_5s"]},
    "price": {"a": ["ret_spot_5s", "dbasis_5s"], "b": ["ret_spot_5s", "ret_perp_5s"],
              "c": ["ret_spot_5s", "dbasis_5s", "ret_spot_5_30"], "d": ["dbasis_5s"]},
    "basis": {"fixed": ["basis_dev"]},
}
E10 = ["qi_spot", "qi_perp", "ofi_spot_5s", "flow_spot_5s", "flow_spot_5_30", "flow_perp_5s", "ret_spot_5s",
       "ret_spot_5_30", "dbasis_5s", "basis_dev"]

F1_GROUPS = [  # (group, non-core, options); fixed in DECISIONS.md, 3 Dec; the first option is the start
    ("spot_queue", False, [["qi_spot"], ["qi_spot", "dimb3_spot"], ["fairdev_spot"], ["dimbw_spot"]]),
    ("perp_queue", False, [["qi_perp"], ["qi_perp", "dimb3_perp"], ["fairdev_perp"]]),
    ("queue_change", True, [[], ["dqi_spot_5s", "dqi_perp_5s"]]),
    ("spot_book_ofi", False, [["ofi_spot_5s"], ["ofi_depth_spot_5s"], ["ofi_spot_5s", "ofi_depth_spot_5s"],
                              ["mlofi_pc1"], ["ofi_depth_spot_5s", "deplimb_spot_5s"]]),
    ("spot_taker_flow", False, [["flow_spot_5s"], ["aggr_depth_spot_5s"], ["flow_spot_5s", "aggr_depth_spot_5s"],
                                ["vimb_spot_5s"], ["flow_spot_5s", "flow_spot_30s"]]),
    ("perp_flow", False, [["flow_perp_5s"], ["pflow_sdepth_5s"], ["flow_perp_5s", "pflow_sdepth_5s"],
                          ["ofi_perp_5s"], ["flow_perp_5s", "ofi_perp_5s"]]),
    ("price", False, [["ret_spot_5s", "dbasis_5s"], ["ret_spot_5s", "ret_perp_1s", "ret_perp_lag1_2", "ret_perp_lag2_5"],
                      ["ret_spot_1s", "ret_spot_5s", "ret_spot_30s", "dbasis_5s"],
                      ["ret_spot_5s", "dbasis_5s", "area_ps_10s"]]),
    ("basis", False, [["basis_dev"], ["basis_z"], ["basis_dev", "basis_z"]]),
    ("cross_exchange", True, [[], ["qi_bybit_perp"], ["qi_bybit_perp", "ret_bybit_perp_5s"]]),
    ("flow_ordering", True, [[], ["area_os_10s"], ["area_ps_10s", "area_os_10s"]]),
]

ARMS = ["B0", "B2", "B3", "B1", "BE10", "R0", "R1", "F0", "F2", "F3", "F1", "Fdir", "Fnoscreen", "F0ext"]
BLOCK_REF = {a: ("F0" if a.startswith("F") else "B0") for a in ARMS}  # whose median alpha is the common alpha
ROLE = {"B0": "reference", "B1": "primary", "B2": "check", "B3": "primary", "BE10": "secondary",
        "R0": "exploratory (snooped)", "R1": "exploratory (snooped)", "F0": "reference",
        "F1": "primary", "F2": "check", "F3": "primary", "Fdir": "secondary", "Fnoscreen": "secondary",
        "F0ext": "secondary"}
PRIMARY = [("B1", "B0"), ("B3", "B0"), ("F1", "F0"), ("F3", "F0")]
SECONDARY = [("BE10", "B0"), ("Fdir", "F0"), ("Fnoscreen", "F0"), ("F0ext", "F0"),
             ("F0", "B0"), ("F1", "B0")]
EXPLORATORY = [("R0", "B0"), ("R1", "B1"), ("R1", "R0")]


def dedupe(cols):
    return list(dict.fromkeys(cols))


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------

class Data:
    """The common sample for horizon h: times, labels, the full feature frame and the baseline frame."""

    def __init__(self, h: int):
        path = latest_features()
        t, y, Xfull, Xbasic = load(h, path)
        self.h, self.t, self.y, self.full = h, t, y, Xfull
        self.input_id = A.metadata(path, "features")["id"]
        self.basic = basic_frame(Xbasic, Xfull)
        self.folds = walk_forward(t, h, N_BLOCKS)


def basic_frame(Xbasic: np.ndarray, Xfull: pd.DataFrame) -> pd.DataFrame:
    """The 10 basic columns plus the derived baseline columns of LIN (and qi_bybit_perp for R0/R1)."""
    b = pd.DataFrame(Xbasic, index=Xfull.index, columns=F.FEATURES)
    b["dbasis_5s"] = b["ret_perp_5s"] - b["ret_spot_5s"]
    b["ret_spot_5_30"] = b["ret_spot_30s"] - b["ret_spot_5s"]
    b["flow_spot_5_30"] = b["flow_spot_30s"] - b["flow_spot_5s"]
    b["qi_avg"] = (b["qi_spot"] + b["qi_perp"]) / 2
    b["qi_bybit_perp"] = Xfull["qi_bybit_perp"].to_numpy(float)
    return b


def cmat(df: pd.DataFrame) -> np.ndarray:
    """Row-major float64 copy. The stored Stage 3 ridges were fitted on row-major arrays; a column-major array holds
    the same values but changes BLAS rounding (about 1e-12 bp), so the baseline arms use this to reproduce them."""
    return np.ascontiguousarray(df.to_numpy(float))


def f32(df: pd.DataFrame) -> np.ndarray:
    """The broad matrices go through float32, as in research/tabular.py."""
    return df.to_numpy(np.float32).astype(float)


# ---------------------------------------------------------------------------------------------
# Inner-validation search helpers. ridge_path and pca_path give exactly the predictions of Ridge(alpha) and
# PCARidge(alpha, k) refitted for each alpha, but prepare the matrices once.
# ---------------------------------------------------------------------------------------------

def ridge_path(Xf, yf, Xv, yv, alphas=ALPHAS) -> dict:
    m = Ridge()
    Z = m._prep_fit(Xf)
    Zv = m._z(np.asarray(Xv, float))
    return {a: E.r2_zero(yv, Zv @ ridge_solve(Z, yf, a)) for a in alphas}


def pca_path(Xf, yf, Xv, yv, ks, alphas=ALPHAS) -> dict:
    """{(k, alpha): inner R²_zero}; k = None means every nonzero component."""
    m = Ridge()
    Z = m._prep_fit(Xf)
    Zv = m._z(np.asarray(Xv, float))
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    nz = int((s > PCA_TOL * s[0]).sum())
    out = {}
    for k in ks:
        kk = nz if k is None else min(k, nz)
        V = vt[:kk].T
        S, Sv = Z @ V, Zv @ V
        for a in alphas:
            out[(k if k is None else kk, a)] = E.r2_zero(yv, Sv @ ridge_solve(S, yf, a))
    return out


def choose(scores: dict, tie=lambda key: 0):
    """Key with the highest score; exact ties go to the smallest tie(key)."""
    best = max(scores.values())
    return min((k for k, v in scores.items() if v == best), key=tie)


def pca_tie(key):  # ties to the smaller k, then the larger alpha
    k, a = key
    return (np.inf if k is None else k, -a)


def df_ridge(D: np.ndarray, alpha: float) -> float:
    s = np.linalg.svd(D, compute_uv=False)
    if alpha == 0:
        return float(np.linalg.matrix_rank(D))
    return float(np.sum(s ** 2 / (s ** 2 + alpha * len(D))))


# ---------------------------------------------------------------------------------------------
# Coefficient stability: implied standardised coefficients and their within-fold bootstrap standard errors
# ---------------------------------------------------------------------------------------------

def basic_map(m: Ridge, cols: list[str], sd: pd.Series, space: list[str]) -> np.ndarray:
    """Matrix M with implied (standardised, basic-space) coefficients = M @ coef_ for a ridge on derived columns."""
    M = np.zeros((len(space), len(cols)))
    for c_i, c in enumerate(cols):
        for j, w in LIN[c].items():
            M[space.index(j), c_i] = sd[j] * w / m.std_[c_i]
    return M


def stability(D: np.ndarray, y: np.ndarray, t: np.ndarray, alpha: float, M: np.ndarray, seed: int) -> dict:
    """Implied coefficients M @ beta at alpha, with block-bootstrap standard errors over the training rows.

    The preprocessing (clipping, standardising, PCA rotation) stays as fitted on all training rows; only the ridge
    solve is repeated on resampled 300 s blocks (gap-aware, research/evaluate.block_ids).
    """
    beta = ridge_solve(D, y, alpha)
    b = E.block_ids(t, np.zeros(len(t)), BOOT_BLOCK)  # nondecreasing, since t is sorted
    nb = b.max() + 1
    m = D.shape[1]
    G = np.zeros((nb, m, m))
    g = np.zeros((nb, m))
    edges = np.r_[0, np.flatnonzero(np.diff(b)) + 1, len(b)]
    for i in range(nb):  # per-block Gram matrices
        sl = slice(edges[i], edges[i + 1])
        G[i], g[i] = D[sl].T @ D[sl], D[sl].T @ y[sl]
    nrow = np.diff(edges)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(COEF_BOOT):
        cnt = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
        n = cnt @ nrow
        gram = np.tensordot(cnt, G, 1) + alpha * n * np.eye(m)
        rhs = cnt @ g
        beta_boot = np.linalg.lstsq(gram, rhs, rcond=None)[0] if alpha == 0 else np.linalg.solve(gram, rhs)
        reps.append(M @ beta_boot)
    return {"implied": (M @ beta).tolist(), "se": np.std(reps, axis=0).tolist()}


# ---------------------------------------------------------------------------------------------
# Arms. Each fold function returns (test predictions, metadata, stability design (D_train, M, names)).
# ---------------------------------------------------------------------------------------------

class Runner:
    def __init__(self, D: Data):
        self.D = D
        self._screen = {}  # (fold, "inner" | "outer") -> Screen, shared by the broad arms

    def rows(self, fo):
        tr_idx = np.flatnonzero(fo.train)
        fit, val = inner_split(self.D.t[tr_idx], self.D.h)
        return tr_idx, tr_idx[fit], tr_idx[val], np.flatnonzero(fo.test)

    def screen(self, fo, kind, idx):
        key = (fo.k, kind)
        if key not in self._screen:
            t0 = time.time()
            self._screen[key] = (Screen(F.FULL_FEATURES).fit(self.D.full.iloc[idx]), time.time() - t0)
        return self._screen[key]

    # --- baseline arms ------------------------------------------------------------------------------
    def _basic_ridge(self, fo, cols_options: dict, space: list[str], extra=()):
        """Ridge on basic-frame columns; cols_options maps a label to a column list, chosen with alpha inside."""
        D, (tr, fi, va, te) = self.D, self.rows(fo)
        B, y = D.basic, D.y
        scores = {}
        for lab, cols in cols_options.items():
            cols = list(cols) + list(extra)
            for a, s in ridge_path(cmat(B.iloc[fi][cols]), y[fi], cmat(B.iloc[va][cols]),
                                   y[va]).items():
                scores[(lab, a)] = s
        lab, alpha = choose(scores)
        cols = list(cols_options[lab]) + list(extra)
        m = Ridge(alpha).fit(cmat(B.iloc[tr][cols]), y[tr])
        pred = m.predict(cmat(B.iloc[te][cols]))
        sd = pd.Series(_clipped_std(cmat(B.iloc[tr][space])), index=space)
        M = basic_map(m, cols, sd, space)
        Dtr = m._z(cmat(B.iloc[tr][cols]))
        meta = {"cols": cols, "choice": lab, "alpha": alpha,
                "inner": {f"{k[0]}|{k[1]:g}": v for k, v in scores.items()},
                "implied_chosen": (M @ m.coef_).tolist(), "space": space, "df": df_ridge(Dtr, alpha)}
        return pred, meta, (Dtr, M, space)

    def _basic_pca(self, fo, ks, space=F.FEATURES):
        D, (tr, fi, va, te) = self.D, self.rows(fo)
        X, y = D.basic[space], D.y
        scores = pca_path(cmat(X.iloc[fi]), y[fi], cmat(X.iloc[va]), y[va], ks)
        k, alpha = choose(scores, pca_tie)
        m = PCARidge(alpha, k=k).fit(cmat(X.iloc[tr]), y[tr])
        pred = m.predict(cmat(X.iloc[te]))
        meta = self._pca_meta(m, scores, k, alpha, cmat(X.iloc[te]), space)
        S = m.scores(cmat(X.iloc[tr]))
        meta["df"] = df_ridge(S, alpha)
        return pred, meta, (S, m.V_, space)

    @staticmethod
    def _pca_meta(m, scores, k, alpha, Xte, names):
        S = m.scores(Xte)
        if S.shape[1] > 1:
            C = np.corrcoef(S, rowvar=False)
            off = np.abs(C[~np.eye(len(C), dtype=bool)])
            oos = {"max_abs_corr": float(off.max()), "mean_abs_corr": float(off.mean())}
        else:
            oos = None
        return {"cols": names, "k": int(m.V_.shape[1]), "k_choice": "all" if k is None else int(k), "alpha": alpha,
                "inner": {f"{'all' if kk is None else kk}|{a:g}": v for (kk, a), v in scores.items()},
                "implied_chosen": m.beta_.tolist(), "space": names, "V": m.V_.tolist(),
                "sv": m.s_.tolist(), "oos_score_corr": oos}

    def B0(self, fo):
        return self._basic_ridge(fo, {"basic": F.FEATURES}, F.FEATURES)

    def R0(self, fo):
        sp = F.FEATURES + ["qi_bybit_perp"]
        return self._basic_ridge(fo, {"ref": F.FEATURES + ["qi_bybit_perp"]}, sp)

    def BE10(self, fo):
        pred, meta, des = self._basic_ridge(fo, {"E10": E10}, F.FEATURES)
        D, (tr, _, _, te) = self.D, self.rows(fo)
        B, y = D.basic, D.y
        a = Ridge(0.0, q=0.0).fit(cmat(B.iloc[tr][E10]), y[tr]).predict(cmat(B.iloc[te][E10]))
        b = Ridge(0.0, q=0.0).fit(cmat(B.iloc[tr][F.FEATURES]), y[tr]).predict(
            cmat(B.iloc[te][F.FEATURES]))
        meta["span_check_rel_diff"] = float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
        return pred, meta, des

    @staticmethod
    def _b1_options():
        names = list(B1_GROUPS)
        out = {}
        for combo in product(*(B1_GROUPS[g].items() for g in names)):
            lab = "".join(k if k != "fixed" else "" for k, _ in combo)
            out[lab] = dedupe(sum((cols for _, cols in combo), []))
        return out

    def B1(self, fo):
        return self._basic_ridge(fo, self._b1_options(), F.FEATURES)

    def R1(self, fo):
        return self._basic_ridge(fo, self._b1_options(), F.FEATURES + ["qi_bybit_perp"], extra=["qi_bybit_perp"])

    def B2(self, fo):
        return self._basic_pca(fo, [None])

    def B3(self, fo):
        return self._basic_pca(fo, list(range(1, len(F.FEATURES) + 1)))

    # --- broad arms ---------------------------------------------------------------------------------
    def _screened(self, fo, drop=()):
        D, (tr, fi, va, te) = self.D, self.rows(fo)
        si, ti = self.screen(fo, "inner", fi)
        so, to = self.screen(fo, "outer", tr)
        ci = [c for c in si.kept if c not in drop]
        co = [c for c in so.kept if c not in drop]
        mats = {"fit": f32(si.transform(D.full.iloc[fi])[ci]), "val": f32(si.transform(D.full.iloc[va])[ci]),
                "tr": f32(so.transform(D.full.iloc[tr])[co]), "te": f32(so.transform(D.full.iloc[te])[co])}
        drift = {"inner_only": sorted(set(ci) - set(co)), "outer_only": sorted(set(co) - set(ci)),
                 "screen_s": [round(ti, 1), round(to, 1)]}
        return mats, ci, co, drift, (tr, fi, va, te)

    def _broad_ridge(self, fo, drop=(), alphas=ALPHAS):
        mats, ci, co, drift, (tr, fi, va, te) = self._screened(fo, drop)
        y = self.D.y
        scores = ridge_path(mats["fit"], y[fi], mats["val"], y[va], alphas)
        alpha = choose(scores)
        m = Ridge(alpha).fit(mats["tr"], y[tr])
        Dtr = m._z(mats["tr"])
        meta = {"cols": co, "inner_cols": ci, "alpha": alpha, "inner": {f"{a:g}": v for a, v in scores.items()},
                "implied_chosen": m.coef_.tolist(), "space": co, "drift": drift, "df": df_ridge(Dtr, alpha)}
        return m.predict(mats["te"]), meta, (Dtr, np.eye(len(co)), co)

    def F0(self, fo):
        return self._broad_ridge(fo)

    def F0ext(self, fo):
        return self._broad_ridge(fo, alphas=ALPHAS_EXT)

    def Fdir(self, fo):
        return self._broad_ridge(fo, drop=DIRECTIONLESS)

    def _broad_pca(self, fo, ks):
        mats, ci, co, drift, (tr, fi, va, te) = self._screened(fo)
        y = self.D.y
        scores = pca_path(mats["fit"], y[fi], mats["val"], y[va], ks)
        k, alpha = choose(scores, pca_tie)
        m = PCARidge(alpha, k=k).fit(mats["tr"], y[tr])
        meta = self._pca_meta(m, scores, k, alpha, mats["te"], co)
        meta.update(inner_cols=ci, drift=drift)
        S = m.scores(mats["tr"])
        meta["df"] = df_ridge(S, alpha)
        return m.predict(mats["te"]), meta, (S, m.V_, co)

    def F2(self, fo):
        return self._broad_pca(fo, [None])

    def F3(self, fo):
        return self._broad_pca(fo, list(F3_KS) + [None])

    def Fnoscreen(self, fo):
        D, (tr, fi, va, te) = self.D, self.rows(fo)
        X, y = D.full[F.FULL_FEATURES], D.y
        scores = ridge_path(f32(X.iloc[fi]), y[fi], f32(X.iloc[va]), y[va])
        alpha = choose(scores)
        m = Ridge(alpha).fit(f32(X.iloc[tr]), y[tr])
        Dtr = m._z(f32(X.iloc[tr]))
        meta = {"cols": F.FULL_FEATURES, "alpha": alpha, "inner": {f"{a:g}": v for a, v in scores.items()},
                "implied_chosen": m.coef_.tolist(), "space": F.FULL_FEATURES, "df": df_ridge(Dtr, alpha)}
        return m.predict(f32(X.iloc[te])), meta, (Dtr, np.eye(len(F.FULL_FEATURES)), F.FULL_FEATURES)

    def _f1_frame(self, idx, pca: GroupPCA) -> pd.DataFrame:
        X = self.D.full.iloc[idx]
        need = dedupe([c for _, _, opts in F1_GROUPS for o in opts for c in o if c != "mlofi_pc1"])
        out = pd.DataFrame(f32(X[need]), columns=need, index=X.index)
        out["mlofi_pc1"] = pca.transform(X[F.FULL_FEATURES])["mlofi_pc1"].to_numpy(np.float32).astype(float)
        return out

    def F1(self, fo):
        D, (tr, fi, va, te) = self.D, self.rows(fo)
        y = D.y
        pca_i = GroupPCA(F.MLOFI).fit(D.full.iloc[fi])
        Xf, Xv = self._f1_frame(fi, pca_i), self._f1_frame(va, pca_i)
        choice = [0] * len(F1_GROUPS)

        def cols_of(ch):
            return dedupe(sum((F1_GROUPS[g][2][o] for g, o in enumerate(ch)), []))

        log, alpha = [], None
        for gi, (name, _, opts) in enumerate(F1_GROUPS):
            sc = {}
            for oi in range(len(opts)):
                ch = choice.copy()
                ch[gi] = oi
                cols = cols_of(ch)
                for a, s in ridge_path(Xf[cols].to_numpy(), y[fi], Xv[cols].to_numpy(), y[va]).items():
                    sc[(oi, a)] = s
            oi, alpha = choose(sc, tie=lambda key: (key[0] != choice[gi], key[0]))  # ties keep the current option
            choice[gi] = oi
            log.append({"group": name, "chosen": opts[oi], "best_inner": sc[(oi, alpha)]})
        cols = cols_of(choice)
        pca_o = GroupPCA(F.MLOFI).fit(D.full.iloc[tr])
        Xtr, Xte = self._f1_frame(tr, pca_o)[cols].to_numpy(), self._f1_frame(te, pca_o)[cols].to_numpy()
        m = Ridge(alpha).fit(Xtr, y[tr])
        Dtr = m._z(Xtr)
        meta = {"cols": cols, "alpha": alpha, "path": log, "implied_chosen": m.coef_.tolist(), "space": cols,
                "uses_bybit_qi": "qi_bybit_perp" in cols, "df": df_ridge(Dtr, alpha)}
        return m.predict(Xte), meta, (Dtr, np.eye(len(cols)), cols)


def _clipped_std(X: np.ndarray) -> np.ndarray:
    """Standard deviation of each column after clipping at its 0.1% / 99.9% quantiles (as Ridge does)."""
    m = Ridge()
    m._prep_fit(X)
    return m.std_


def common_alpha(h: int, ref: str) -> float:
    J = A.metadata(OUT / f"{ref}_h{h}.parquet", "oof")["study_info"]
    return float(np.median([f["alpha"] for f in J["folds"]]))  # 5 folds: the middle value, a grid point


def run_arm(R: Runner, arm: str) -> None:
    D, h = R.D, R.D.h
    rows, folds, designs = [], [], []
    t_all = time.time()
    for fo in D.folds:
        t0 = time.time()
        pred, meta, des = getattr(R, arm)(fo)
        meta.update(fold=fo.k, n_train=int(fo.train.sum()), n_test=int(fo.test.sum()),
                    fold_s=round(time.time() - t0, 2))
        folds.append(meta)
        designs.append(des)
        rows.append(pd.DataFrame({"t": D.t[fo.test], "fold": fo.k, "y": D.y[fo.test], "yhat": pred}))
        print(f"{arm} h={h} fold {fo.k}: R2_zero {E.r2_zero(D.y[fo.test], pred):+.5f}, alpha {meta['alpha']:g}"
              f"{', k ' + str(meta['k']) if 'k' in meta else ''}, {len(meta['cols'])} cols ({meta['fold_s']} s)",
              flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"arm": arm, "h": h, "folds": folds, "wall_s": round(time.time() - t_all, 1)}
    A.write_frame(OUT / f"{arm}_h{h}.parquet", pd.concat(rows), "oof",
                  input_id=D.input_id, model=arm, horizon=h, study_info=out)
    ref = BLOCK_REF[arm]
    if not (OUT / f"{ref}_h{h}.parquet").exists():
        raise FileNotFoundError(f"run {ref} first: its median alpha is the common alpha for {arm}")
    a_c = common_alpha(h, ref)
    t0 = time.time()
    for fo, meta, (Dtr, M, names) in zip(D.folds, folds, designs):
        st = stability(np.asarray(Dtr, float), D.y[fo.train], D.t[fo.train], a_c, np.asarray(M, float), seed=fo.k)
        meta["stab"] = {"alpha": a_c, "space": names, **st}
    out["stab_s"] = round(time.time() - t0, 1)
    A.write_frame(OUT / f"{arm}_h{h}.parquet", pd.concat(rows), "oof",
                  input_id=D.input_id, model=arm, horizon=h, study_info=out)
    (OUT / f"{arm}_h{h}.json").write_text(json.dumps(out, default=float))


# ---------------------------------------------------------------------------------------------
# Diagnostics (training rows of each outer fold only)
# ---------------------------------------------------------------------------------------------

def _inv_ss(x):
    return np.sign(x) * x ** 2


def _identity(lhs, rhs, terms_clipped=None):
    r = lhs - rhs
    return {"max_abs": float(np.max(np.abs(r))), "rel_sd": float(np.std(r) / np.std(lhs)),
            "share_clipped": None if terms_clipped is None else float(terms_clipped.mean())}


def identity_checks(D: Data, idx: np.ndarray) -> dict:
    full, B = D.full.iloc[idx], D.basic.iloc[idx]
    out = {}

    def stages(terms: dict, lhs_fn, rhs_fn, fixed: dict | None = None):
        res = {}
        raw = {k: v.to_numpy(float) for k, v in terms.items()}
        res["raw"] = _identity(lhs_fn(raw), rhs_fn(raw))
        fx = raw if fixed is None else {k: fixed[k](v) for k, v in raw.items()}
        res["after_fixed_transforms"] = _identity(lhs_fn(fx), rhs_fn(fx))
        f3 = {k: v.astype(np.float32).astype(float) for k, v in fx.items()}
        res["after_float32"] = _identity(lhs_fn(f3), rhs_fn(f3))
        clipped = np.zeros(len(idx), dtype=bool)
        wz = {}
        for k, v in f3.items():
            lo, hi = np.quantile(v, [0.001, 0.999])
            clipped |= (v < lo) | (v > hi)
            wz[k] = np.clip(v, lo, hi)
        res["after_winsorisation"] = _identity(lhs_fn(wz), rhs_fn(wz), clipped)
        return res

    out["(i) A__ret_perp_5s - A__ret_spot_5s = dbasis_5s"] = stages(
        {"rp": B["ret_perp_5s"], "rs": B["ret_spot_5s"], "db": full["dbasis_5s"]},
        lambda d: d["rp"] - d["rs"], lambda d: d["db"])
    out["(ii) dbasis_5s = ret_perp_1s + ret_perp_lag1_2 + ret_perp_lag2_5 - ret_spot_5s"] = stages(
        {"db": full["dbasis_5s"], "p1": full["ret_perp_1s"], "p12": full["ret_perp_lag1_2"],
         "p25": full["ret_perp_lag2_5"], "rs": full["ret_spot_5s"]},
        lambda d: d["db"], lambda d: d["p1"] + d["p12"] + d["p25"] - d["rs"])
    # (iii) on the window sums: the stored features are signed square roots, so "raw" undoes them exactly
    t3 = {"pos": full["ofi_pos_spot_5s"], "neg": full["ofi_neg_spot_5s"], "ofi": full["ofi_spot_5s"]}
    raw = {k: _inv_ss(v) for k, v in t3.items()}
    out["(iii) ofi_pos + ofi_neg = ofi (spot, 5 s)"] = stages(
        raw, lambda d: d["ofi"], lambda d: d["pos"] + d["neg"], fixed={k: F.ss for k in raw})
    return out


def matrix_diagnostics(X: np.ndarray, names: list[str], spearman_rows: int = 50_000) -> dict:
    n = len(X)
    sub = np.linspace(0, n - 1, min(n, spearman_rows)).astype(int)
    m = Ridge()
    Z = m._prep_fit(X)
    pear = np.corrcoef(Z, rowvar=False)
    spear = pd.DataFrame(X[sub], columns=names).rank().corr().to_numpy()
    s = np.linalg.svd(Z / np.sqrt(n), compute_uv=False)
    _, s_w, vt_w = np.linalg.svd(Z, full_matrices=False)
    # exact dependencies on the matrix before winsorisation (standardised only)
    Xs = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    _, s_r, vt_r = np.linalg.svd(Xs, full_matrices=False)
    exact = []
    for j in np.flatnonzero(s_r / s_r[0] < 1e-8):
        v = vt_r[j] / np.where(X.std(0) > 0, X.std(0), 1)  # in raw units
        v = v / np.max(np.abs(v))
        exact.append({names[i]: round(float(v[i]), 4) for i in np.flatnonzero(np.abs(v) > 1e-3)})
    # Belsley-Kuh-Welsch variance-decomposition proportions (winsorised, standardised matrix)
    phi = (vt_w.T ** 2) / (s_w ** 2)
    prop = phi / phi.sum(axis=1, keepdims=True)
    eta = s_w[0] / s_w
    bkw = [{"condition_index": float(eta[j]),
            "features": {names[i]: round(float(prop[i, j]), 3) for i in np.flatnonzero(prop[:, j] > 0.5)}}
           for j in np.flatnonzero(eta > 30)]
    try:
        vif = np.diag(np.linalg.inv(pear))
    except np.linalg.LinAlgError:
        vif = np.full(len(names), np.inf)
    off = np.abs(pear) - np.eye(len(names))
    maxpair = off.max(axis=1)
    in_exact = {k for d in exact for k in d}
    cls = {}
    for i, c in enumerate(names):
        if c in in_exact:
            cls[c] = "exact"
        elif maxpair[i] >= 0.9:
            cls[c] = "pairwise"
        elif vif[i] >= 10:
            cls[c] = "several-feature"
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if max(abs(pear[i, j]), abs(spear[i, j])) >= 0.8:
                pairs.append((names[i], names[j], round(float(pear[i, j]), 3), round(float(spear[i, j]), 3)))
    return {"n": n, "p": len(names), "names": names, "sv": s.tolist(), "cond": float(s[0] / s[-1]),
            "rank_1e-10": int((s / s[0] > 1e-10).sum()), "rank_eff_1e-3": int((s / s[0] > 1e-3).sum()),
            "exact": exact, "bkw": bkw, "vif": dict(zip(names, map(float, vif))), "class": cls, "pairs_0.8": pairs}


def diagnose(h: int) -> None:
    D = Data(h)
    out = {"h": h, "folds": []}
    for fo in D.folds:
        tr = np.flatnonzero(fo.train)
        t0 = time.time()
        scr = Screen(F.FULL_FEATURES).fit(D.full.iloc[tr])
        res = {"fold": fo.k, "n_train": len(tr),
               "baseline": matrix_diagnostics(D.basic.iloc[tr][F.FEATURES].to_numpy(float), F.FEATURES),
               "screened": matrix_diagnostics(f32(scr.transform(D.full.iloc[tr])), scr.kept),
               "all104": matrix_diagnostics(f32(D.full.iloc[tr][F.FULL_FEATURES]), F.FULL_FEATURES),
               "identities": identity_checks(D, tr), "s": round(time.time() - t0, 1)}
        out["folds"].append(res)
        print(f"diagnose h={h} fold {fo.k}: cond baseline {res['baseline']['cond']:.1f}, screened "
              f"{res['screened']['cond']:.3g}, all104 {res['all104']['cond']:.3g}; exact dependencies "
              f"{len(res['screened']['exact'])} / {len(res['all104']['exact'])} ({res['s']} s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"diagnostics_h{h}.json").write_text(json.dumps(out, default=float))


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------

def _load(arm, h):
    p = OUT / f"{arm}_h{h}.parquet"
    if not p.exists():
        return None, None
    return (A.read_frame(p, "oof", input_id=A.metadata(latest_features(), "features")["id"], horizon=h),
            A.metadata(p, "oof")["study_info"])


def checks(h: int) -> list[tuple[str, bool, str]]:
    res = []

    def stored(name):
        return A.read_frame(OOF / f"{name}_h{h}.parquet", "oof",
                            input_id=A.metadata(latest_features(), "features")["id"], horizon=h)["yhat"].to_numpy()

    def get(arm):
        P, J = _load(arm, h)
        return (None, None) if P is None else (P["yhat"].to_numpy(), J)

    for arm, name, tol in (("B0", "ridge_basic", 1e-12), ("F0", "ridge_full", 1e-10), ("R0", "ridge_ref", 1e-12)):
        p, _ = get(arm)
        if p is None:
            res.append((f"{arm} reproduces stored {name}", False, "not run"))
            continue
        d = float(np.max(np.abs(p - stored(name))))
        res.append((f"{arm} reproduces stored {name} (max |diff| ≤ {tol:g})", d <= tol, f"{d:.2e}"))
    for a, b in (("B2", "B0"), ("F2", "F0")):
        pa, Ja = get(a)
        pb, Jb = get(b)
        if pa is None or pb is None:
            res.append((f"{a} ≡ {b}", False, "not run"))
            continue
        rel = float(np.max(np.abs(pa - pb)) / np.max(np.abs(pb)))
        same_a = [fa["alpha"] for fa in Ja["folds"]] == [fb["alpha"] for fb in Jb["folds"]]
        inner = max(abs(fa["inner"][f"all|{float(k):g}"] - v) for fa, fb in zip(Ja["folds"], Jb["folds"])
                    for k, v in ((kk.split("|")[-1], vv) for kk, vv in fb["inner"].items()))
        ok = rel <= 1e-8 and same_a and inner <= 1e-10
        res.append((f"{a} ≡ {b} (relative diff ≤ 1e-8, same alpha in every fold, inner R² equal at every alpha)", ok,
                    f"rel {rel:.2e}; same alpha {same_a}; max inner diff {inner:.1e}"))
    _, Je = get("BE10")
    if Je is None:
        res.append(("BE10 ≡ B0 at alpha 0 without winsorisation", False, "not run"))
    else:
        d = max(f["span_check_rel_diff"] for f in Je["folds"])
        res.append(("BE10 ≡ B0 at alpha 0 without winsorisation (relative diff ≤ 1e-8)", d <= 1e-8, f"{d:.2e}"))
    return res


def _pp(x):
    return f"{100 * x:+.3f}"


def _cmp_row(c, a, b):
    ci = c["ci"]
    return (f"| {a} vs {b} | {_pp(c['dr2'])} | {c['folds_positive']}/5 | "
            + " | ".join(f"[{_pp(lo)}, {_pp(hi)}]" for lo, hi in ci.values()))


def stab_summary(J, arms_shared=None):
    """Per arm: implied coefficients at the common alpha, over the features present in every fold."""
    spaces = [f["stab"]["space"] for f in J["folds"]]
    common = [c for c in spaces[0] if all(c in s for s in spaces)]
    if arms_shared is not None:
        common = [c for c in common if c in arms_shared]
    imp = np.array([[f["stab"]["implied"][f["stab"]["space"].index(c)] for c in common] for f in J["folds"]])
    se = np.array([[f["stab"]["se"][f["stab"]["space"].index(c)] for c in common] for f in J["folds"]])
    nz = np.all(np.abs(imp) > 1e-12, axis=0)
    return common, imp, se, nz


def stab_compare(Ja, Jb):
    """Pre-registered stability criteria for arm a against reference b, on shared nonzero features."""
    ca, ia, sa, za = stab_summary(Ja)
    cb, ib, sb, zb = stab_summary(Jb)
    shared = [c for c in ca if c in cb and za[ca.index(c)] and zb[cb.index(c)]]
    if not shared:
        return None
    A = ia[:, [ca.index(c) for c in shared]]
    Bm = ib[:, [cb.index(c) for c in shared]]
    SA = sa[:, [ca.index(c) for c in shared]]
    SB = sb[:, [cb.index(c) for c in shared]]
    def cv(X):
        return np.median(X.std(0) / np.abs(X.mean(0)))

    def signs(X):
        return int(np.sum(np.all(np.sign(X) == np.sign(X[0]), axis=0)))
    return {"shared": shared, "cv_a": float(cv(A)), "cv_b": float(cv(Bm)), "se_a": float(np.median(SA)),
            "se_b": float(np.median(SB)), "signs_a": signs(A), "signs_b": signs(Bm)}


def report() -> None:
    out = ["# Redundancy study (development data, purged walk-forward, ridge only)", "",
           f"Generated {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by `python -m research.redundancy report`. "
           "Pre-registered in DECISIONS.md (3 Dec). The frozen holdout was not read.", ""]
    summary = {}
    for h in (5, 30):
        chk = checks(h)
        out += [f"## h = {h} s", "", "### Implementation checks", "", "| check | pass | value |", "|---|---|---|"]
        out += [f"| {n} | {'yes' if ok else '**NO**'} | {v} |" for n, ok, v in chk]
        summary[h] = {"checks": chk}
        if not all(ok for _, ok, _ in chk):
            out += ["", "**At least one check failed: results are not tabulated.**", ""]
            continue
        P, J = {}, {}
        for a in ARMS:
            p, j = _load(a, h)
            if p is not None:
                P[a], J[a] = p, j
        base = A.align_predictions(P)
        y, t, folds = base["y"].to_numpy(), base["t"].to_numpy(), base["fold"].to_numpy()
        out += ["", f"{len(y):,} out-of-sample rows, identical for every arm.", "", "### Accuracy", "",
                "| arm | role | columns or k by fold | R²_zero | IC | RMSE bp | R²_zero by fold | alpha by fold | "
                "wall s |", "|---|---|---|---|---|---|---|---|---|"]
        summary[h]["arms"] = {}
        for a in P:
            yh = P[a]["yhat"].to_numpy()
            s = E.summary(y, yh, h)
            fr = [E.r2_zero(y[folds == k], yh[folds == k]) for k in np.unique(folds)]
            size = [f.get("k", len(f["cols"])) for f in J[a]["folds"]]
            summary[h]["arms"][a] = {**s, "r2_by_fold": fr, "size": size}
            out.append(f"| {a} | {ROLE[a]} | {', '.join(map(str, size))} | {100 * s['r2_zero']:.3f}% | "
                       f"{s['ic']:.4f} | {s['rmse_bp']:.4f} | " + ", ".join(f"{100 * r:.2f}" for r in fr) + " | "
                       + ", ".join(f"{f['alpha']:g}" for f in J[a]["folds"]) + f" | {J[a]['wall_s']} |")
        dl = DELTA[h]
        out += ["", f"### Primary comparisons (Bonferroni level {100 * LEVEL:.3f}%, δ = {100 * dl:.2f} R² points)",
                "", "ΔR²_zero in points (positive = the first arm is better). Gap-aware bootstrap, blocks of "
                "300 s and 1,800 s inside runs of consecutive seconds, resampled within each fold.", "",
                "| comparison | ΔR² | folds > 0 | CI 300 s | CI 1,800 s | improves | significantly worse | "
                "inside ±δ | verdict |", "|---|---|---|---|---|---|---|---|---|"]
        summary[h]["primary"] = {}
        for a, b in PRIMARY:
            if a not in P or b not in P:
                continue
            c = E.compare(y, P[b]["yhat"], P[a]["yhat"], t, folds, LEVEL, dl)
            verdict = ("improves" if c["improves"] else "no material difference" if c["within_delta"]
                       else "inconclusive")
            summary[h]["primary"][f"{a}_vs_{b}"] = {**c, "verdict": verdict}
            out.append(_cmp_row(c, a, b) + f" | {'yes' if c['improves'] else 'no'} | "
                       f"{'yes' if c['worse'] else 'no'} | {'yes' if c['within_delta'] else 'no'} | **{verdict}** |")
        for title, pairs in (("Secondary comparisons (95%, unadjusted)", SECONDARY),
                             ("Exploratory comparisons (95%, unadjusted; R0/R1 use a snooped feature)", EXPLORATORY)):
            out += ["", f"### {title}", "", "| comparison | ΔR² | folds > 0 | CI 300 s | CI 1,800 s | improves | "
                    "significantly worse | inside ±δ |", "|---|---|---|---|---|---|---|---|"]
            for a, b in pairs:
                if a not in P or b not in P:
                    continue
                c = E.compare(y, P[b]["yhat"], P[a]["yhat"], t, folds, 0.95, dl)
                summary[h].setdefault("other", {})[f"{a}_vs_{b}"] = c
                out.append(_cmp_row(c, a, b) + f" | {'yes' if c['improves'] else 'no'} | "
                           f"{'yes' if c['worse'] else 'no'} | {'yes' if c['within_delta'] else 'no'} |")
        # choices
        out += ["", "### What the inner validation chose", ""]
        for a in ("B1", "R1", "B3", "F3"):
            if a in J:
                out.append(f"* {a}: " + "; ".join(
                    f"fold {f['fold']}: {f.get('choice', f.get('k_choice'))}, alpha {f['alpha']:g}"
                    + (f", df {f['df']:.1f}" if f.get("df") is not None else "") for f in J[a]["folds"]))
        if "B1" in J:
            out.append("* B1 columns by fold: " + "; ".join(f"{f['fold']}: {', '.join(f['cols'])}"
                                                           for f in J["B1"]["folds"]))
        if "F1" in J:
            for f in J["F1"]["folds"]:
                out.append(f"* F1 fold {f['fold']} (alpha {f['alpha']:g}, {len(f['cols'])} columns"
                           f"{', uses qi_bybit_perp: flagged' if f['uses_bybit_qi'] else ''}): "
                           + "; ".join(f"{p['group']} → {', '.join(p['chosen']) or 'none'}" for p in f["path"]))
        if "F0" in J:
            out.append("* Screen drift (columns kept by the inner screen but not the outer one / the reverse): "
                       + "; ".join(f"fold {f['fold']}: {len(f['drift']['inner_only'])} / {len(f['drift']['outer_only'])}"
                                   for f in J["F0"]["folds"]))
        for a in ("B2", "B3", "F2", "F3"):
            if a in J:
                oc = [f["oos_score_corr"] for f in J[a]["folds"]]
                out.append(f"* {a} out-of-sample correlation of component scores, max |r| by fold: "
                           + ", ".join("n/a" if o is None else f"{o['max_abs_corr']:.3f}" for o in oc))
        # stability
        out += ["", "### Coefficient stability (implied standardised coefficients at the common alpha)", "",
                "The common alpha is the median alpha chosen by B0 (baseline arms) or F0 (broad arms). Standard "
                "errors: 200 gap-aware 300 s block-bootstrap refits of each fold's training rows, preprocessing "
                "held fixed. Coefficients of the baseline arms are mapped onto the 10 basic features.", ""]
        for a in ("B0", "B1", "B2", "B3", "BE10", "R0", "R1"):
            if a not in J:
                continue
            common, imp, se, nz = stab_summary(J[a])
            out += [f"**{a}** (alpha {J[a]['folds'][0]['stab']['alpha']:g}):", "",
                    "| feature | " + " | ".join(f"fold {f['fold']}" for f in J[a]["folds"]) + " | sign stable | "
                    "median SE |", "|---|" + "---|" * (len(J[a]["folds"]) + 2)]
            for i, c in enumerate(common):
                out.append(f"| {c} | " + " | ".join(f"{v:+.3f}" for v in imp[:, i]) + " | "
                           f"{'yes' if np.all(np.sign(imp[:, i]) == np.sign(imp[0, i])) else 'no'} | "
                           f"{np.median(se[:, i]):.3f} |")
            out.append("")
        out += ["Pre-registered stability criteria (shared features with nonzero implied coefficients in every "
                "fold of both arms):", "", "| arm vs reference | shared | median CV (arm / ref) | CV change | "
                "median SE (arm / ref) | signs stable (arm / ref) | non-inferior | meets all |",
                "|---|---|---|---|---|---|---|---|"]
        summary[h]["stability"] = {}
        for a, b in PRIMARY + [("BE10", "B0"), ("Fdir", "F0")]:
            if a not in J or b not in J:
                continue
            s = stab_compare(J[a], J[b])
            if s is None:
                continue
            ni = summary[h]["primary"].get(f"{a}_vs_{b}", {}).get("noninferior")
            ch = s["cv_a"] / s["cv_b"] - 1
            meets = (ch <= -0.25 and s["se_a"] < s["se_b"] and s["signs_a"] >= s["signs_b"] and bool(ni))
            summary[h]["stability"][f"{a}_vs_{b}"] = {**s, "cv_change": ch, "noninferior": ni, "meets": meets}
            out.append(f"| {a} vs {b} | {len(s['shared'])} | {s['cv_a']:.3f} / {s['cv_b']:.3f} | {100 * ch:+.0f}% | "
                       f"{s['se_a']:.4f} / {s['se_b']:.4f} | {s['signs_a']} / {s['signs_b']} | "
                       f"{'n/a (secondary)' if ni is None else 'yes' if ni else 'no'} | "
                       f"{'yes' if meets else 'no'} |")
        # principal angles for B3
        if "B3" in J:
            ang = []
            fs = J["B3"]["folds"]
            for f1, f2 in zip(fs, fs[1:]):
                V1, V2 = np.array(f1["V"]), np.array(f2["V"])
                k = min(V1.shape[1], V2.shape[1])
                cos = np.clip(np.linalg.svd(V1[:, :k].T @ V2[:, :k], compute_uv=False), -1, 1)
                ang.append(float(np.degrees(np.arccos(cos.min()))))
            out += ["", "B3 largest principal angle between the component subspaces of adjacent folds (degrees): "
                    + ", ".join(f"{x:.1f}" for x in ang) + "."]
        out.append("")
        # diagnostics
        dp = OUT / f"diagnostics_h{h}.json"
        if dp.exists():
            Dg = json.loads(dp.read_text())
            out += ["### Redundancy diagnostics (training rows of each outer fold)", "",
                    "| fold | matrix | p | condition number | rank (1e-10) | effective rank (1e-3) | exact dependencies |"
                    " several-feature (VIF ≥ 10, no pair ≥ 0.9) | pairwise (≥ 0.9) |", "|---|---|---|---|---|---|---|---|---|"]
            for f in Dg["folds"]:
                for mname in ("baseline", "screened", "all104"):
                    m = f[mname]
                    cl = m["class"]
                    out.append(f"| {f['fold']} | {mname} | {m['p']} | {m['cond']:.3g} | {m['rank_1e-10']} | "
                               f"{m['rank_eff_1e-3']} | {len(m['exact'])} | "
                               f"{sum(v == 'several-feature' for v in cl.values())} | "
                               f"{sum(v == 'pairwise' for v in cl.values())} |")
            last = Dg["folds"][-1]
            out += ["", f"Fold {last['fold']} detail.", ""]
            for mname in ("baseline", "screened", "all104"):
                m = last[mname]
                out.append(f"* **{mname}**: exact dependencies (raw units, largest coefficient 1): "
                           + ("; ".join(" ".join(f"{v:+g}·{k}" for k, v in d.items()) for d in m["exact"]) or "none"))
                out.append("  * condition indices > 30 with variance proportions > 0.5: "
                           + ("; ".join(f"{b['condition_index']:.0f}: {', '.join(b['features'])}" for b in m["bkw"]
                                        if b["features"]) or "none"))
                top = sorted(m["vif"].items(), key=lambda kv: -kv[1])[:8]
                out.append("  * largest VIFs: " + ", ".join(f"{k} {v:.3g}" for k, v in top))
                pairs = sorted(m["pairs_0.8"], key=lambda r: -max(abs(r[2]), abs(r[3])))
                out.append(f"  * pairs with |ρ| ≥ 0.8 (Pearson on the clipped matrix, Spearman on ranks): {len(pairs)}"
                           + (": " + "; ".join(f"{a}–{b} {p:+.2f}/{s:+.2f}" for a, b, p, s in pairs[:25]) if pairs else "")
                           + (" …" if len(pairs) > 25 else ""))
            out += ["", "Identity checks (fold-by-fold maximum over folds of each statistic):", "",
                    "| identity | stage | max abs residual | residual sd / sd(lhs) | rows with a term clipped |",
                    "|---|---|---|---|---|"]
            for name in Dg["folds"][0]["identities"]:
                for stage in Dg["folds"][0]["identities"][name]:
                    vals = [f["identities"][name][stage] for f in Dg["folds"]]
                    sc = [v["share_clipped"] for v in vals if v["share_clipped"] is not None]
                    out.append(f"| {name} | {stage} | {max(v['max_abs'] for v in vals):.3g} | "
                               f"{max(v['rel_sd'] for v in vals):.3g} | "
                               f"{f'{100 * max(sc):.2f}%' if sc else ''} |")
            out.append("")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.with_suffix(".md").write_text("\n".join(out) + "\n")
    REPORT.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {REPORT.with_suffix('.md')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", default="all", choices=ARMS + ["all"])
    r.add_argument("--h", type=int, nargs="*", default=[5, 30])
    d = sub.add_parser("diagnose")
    d.add_argument("--h", type=int, nargs="*", default=[5, 30])
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        for h in a.h:
            R = Runner(Data(h))
            for arm in (ARMS if a.arm == "all" else [a.arm]):
                run_arm(R, arm)
    elif a.cmd == "diagnose":
        for h in a.h:
            diagnose(h)
    else:
        report()


if __name__ == "__main__":
    main()

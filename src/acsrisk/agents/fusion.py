"""Decision-level evidence fusion, calibration and deferral (docs/02 §6, E6)."""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from acsrisk.metrics import logit

MODS = ("ecg", "clin", "lab")


def features(A: dict, rows, with_tmt: bool, p_tmt=None) -> np.ndarray:
    cols = []
    for m in MODS:
        av = A[m]["avail"][rows].astype(float)
        cols += [np.where(av == 1, logit(A[m]["p"][rows]), 0.0), np.nan_to_num(A[m]["u"][rows]), av]
    if with_tmt:
        cols.append(logit(p_tmt[rows]))
    return np.column_stack(cols)


def fit_stack(A, y, fit_rows, with_tmt=False, p_tmt=None):
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(features(A, fit_rows, with_tmt, p_tmt), y[fit_rows])
    return lambda rows: lr.predict_proba(features(A, rows, with_tmt, p_tmt))[:, 1]


def fit_gated(A, y, fit_rows, alphas=(0.0, 1.0, 3.0, 10.0, 30.0)):
    """Uncertainty-gated pooling: logit = sum_m w_m logit p_m, w_m ∝ avail_m * exp(-alpha u_m)."""
    def pooled(rows, alpha):
        L = np.column_stack([logit(A[m]["p"][rows]) for m in MODS])
        U = np.column_stack([np.nan_to_num(A[m]["u"][rows]) for m in MODS])
        V = np.column_stack([A[m]["avail"][rows] for m in MODS]).astype(float)
        W = V * np.exp(-alpha * U)
        W = W / np.clip(W.sum(1, keepdims=True), 1e-9, None)
        return (W * L).sum(1, keepdims=True)

    best = None
    for a in alphas:
        lr = LogisticRegression(max_iter=1000).fit(pooled(fit_rows, a), y[fit_rows])
        ll = lr.score(pooled(fit_rows, a), y[fit_rows])
        if best is None or ll > best[0]:
            best = (ll, a, lr)
    _, alpha, lr = best
    return lambda rows: lr.predict_proba(pooled(rows, alpha))[:, 1]


def calibrate(p, y, calib_rows, val_rows):
    """Platt vs isotonic, chosen by Brier on validation; both fitted on calib."""
    x = logit(p)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(x[calib_rows, None], y[calib_rows])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p[calib_rows], y[calib_rows])
    cands = {"platt": platt.predict_proba(x[:, None])[:, 1], "isotonic": iso.predict(p)}
    brier = {k: np.mean((v[val_rows] - y[val_rows]) ** 2) for k, v in cands.items()}
    best = min(brier, key=brier.get)
    return cands[best], best


def aggregate_uncertainty(A, rows):
    U = np.column_stack([np.nan_to_num(A[m]["u"][rows]) for m in MODS])
    V = np.column_stack([A[m]["avail"][rows] for m in MODS]).astype(float)
    return (U * V).sum(1) / np.clip(V.sum(1), 1, None)


def risk_coverage(y, p, u, loss="brier", n=50):
    """Selective prediction: keep the most certain fraction; returns coverages, risks and AURC."""
    order = np.argsort(u)
    err = (p - y) ** 2
    cov = np.linspace(0.1, 1.0, n)
    risk = np.array([err[order[: max(1, int(c * len(y)))]].mean() for c in cov])
    return cov, risk, float(getattr(np, "trapezoid", getattr(np, "trapz", None))(risk, cov) / (cov[-1] - cov[0]))

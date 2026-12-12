"""Evaluation metrics (docs/03_EXPERIMENTS_AND_STATISTICS.md §2 and §4)."""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def calibration_slope_intercept(y, p):
    """Slope: logistic fit of y on logit(p). Intercept: calibration-in-the-large (slope fixed at 1)."""
    x = logit(p)

    def nll(w, fix_slope=False):
        a, b = (w[0], 1.0) if fix_slope else (w[0], w[1])
        z = a + b * x
        return np.sum(np.logaddexp(0, z) - y * z)

    slope = optimize.minimize(nll, x0=[0.0, 1.0], method="L-BFGS-B").x[1]
    intercept = optimize.minimize(lambda w: nll(w, True), x0=[0.0], method="L-BFGS-B").x[0]
    return float(slope), float(intercept)


def threshold_for_sensitivity(y, p, target):
    """Highest threshold whose sensitivity >= target (rule-out)."""
    pos = np.sort(p[y == 1])
    if len(pos) == 0:
        return 0.0
    k = int(np.floor((1 - target) * len(pos)))
    return float(pos[k]) if k < len(pos) else float(pos[-1])


def threshold_for_specificity(y, p, target):
    """Lowest threshold whose specificity >= target (rule-in)."""
    neg = np.sort(p[y == 0])
    if len(neg) == 0:
        return 1.0
    k = int(np.ceil(target * len(neg))) - 1
    return float(neg[min(max(k, 0), len(neg) - 1)]) + 1e-12


def at_threshold(y, p, thr):
    pred = p >= thr
    tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
    fn = np.sum(~pred & (y == 1)); tn = np.sum(~pred & (y == 0))
    div = lambda a, b: float(a / b) if b else float("nan")  # noqa: E731
    return {"sens": div(tp, tp + fn), "spec": div(tn, tn + fp), "ppv": div(tp, tp + fp),
            "npv": div(tn, tn + fn), "frac_positive": float(pred.mean())}


def point_metrics(y, p, thresholds: dict | None = None, ece_bins=15) -> dict:
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "prevalence": float(y.mean())}
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
        out["calib_slope"], out["calib_intercept"] = calibration_slope_intercept(y, p)
    else:
        out["auroc"] = out["auprc"] = out["calib_slope"] = out["calib_intercept"] = float("nan")
    out["brier"] = float(np.mean((p - y) ** 2))
    out["ece"] = ece(y, p, ece_bins)
    for name, thr in (thresholds or {}).items():
        for k, v in at_threshold(y, p, thr).items():
            out[f"{name}_{k}"] = v
    return out


def cluster_bootstrap(y, preds: dict, groups, n_boot, seed, fn):
    """Patient-level bootstrap. preds: name -> prob array. fn(y, p) -> scalar.
    Returns name -> (n_boot,) array of statistics (NaN where undefined)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    res = {k: np.full(n_boot, np.nan) for k in preds}
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        for k, p in preds.items():
            res[k][b] = fn(yb, p[idx])
    return res


def ci(values):
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


# ------------------------------------------------------------------ DeLong (Sun & Xu 2014)
def _midrank(x):
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_test(y, p1, p2):
    """Two-sided p-value for AUROC(p1) == AUROC(p2) on the same samples."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    preds = np.vstack([p1, p2])
    v01, v10 = [], []
    aucs = []
    for p in preds:
        x, yv = p[pos], p[neg]
        tx, ty, tz = _midrank(x), _midrank(yv), _midrank(np.concatenate([x, yv]))
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1.0 - (tz[m:] - ty) / m)
    sx, sy = np.cov(np.array(v01)), np.cov(np.array(v10))
    s = sx / m + sy / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    if var <= 0:
        return float("nan")
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(2 * stats.norm.sf(abs(z)))


def holm(pvals: dict) -> dict:
    items = sorted((v, k) for k, v in pvals.items() if np.isfinite(v))
    m, out, running = len(items), {}, 0.0
    for i, (v, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * v))
        out[k] = running
    for k, v in pvals.items():
        out.setdefault(k, float("nan"))
    return out


def net_benefit(y, p, thresholds):
    n = len(y)
    res = []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
        res.append(tp / n - fp / n * t / (1 - t))
    return np.array(res)

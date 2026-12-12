"""Agent predictive heads (docs/02 §5.1, E4/E5): deep ensemble (default), single MLP, MC-dropout,
logistic regression, gradient boosting. All share fit / predict -> (p, u) on standardised inputs."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score


class _MLP(nn.Module):
    def __init__(self, d_in, hidden, n_layers, dropout):
        super().__init__()
        layers, d = [], d_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _train_mlp(X, y, Xv, yv, cfg, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = _MLP(X.shape[1], cfg["hidden"], cfg["n_layers"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    pw = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), device=device, dtype=torch.float32)
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    Xvt = torch.as_tensor(Xv, dtype=torch.float32, device=device)
    best, best_state, bad = -1.0, None, 0
    for _ in range(cfg["max_epochs"]):
        m.train()
        perm = rng.permutation(len(y))
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = torch.as_tensor(perm[i:i + cfg["batch_size"]], device=device)
            loss = nn.functional.binary_cross_entropy_with_logits(m(Xt[idx]), yt[idx], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            pv = torch.sigmoid(m(Xvt)).cpu().numpy()
        ap = average_precision_score(yv, pv) if 0 < yv.sum() < len(yv) else 0.0
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    m.load_state_dict(best_state)
    m.eval()
    return m


class Head:
    """name in {deep_ensemble, mlp, mc_dropout, logreg, gbm}. predict returns logits-mean prob and uncertainty."""

    def __init__(self, name: str, cfg: dict, seed: int, device: torch.device, mc_passes: int = 30):
        self.name, self.cfg, self.seed, self.device, self.mc_passes = name, cfg, seed, device, mc_passes
        self.models = []

    def fit(self, X, y, Xv, yv):
        if self.name == "logreg":
            self.models = [LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(X, y)]
        elif self.name == "gbm":
            self.models = [HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, max_iter=400,
                                                          early_stopping=True, class_weight="balanced",
                                                          random_state=self.seed).fit(X, y)]
        else:
            n = self.cfg["n_members"] if self.name == "deep_ensemble" else 1
            self.models = [_train_mlp(X, y, Xv, yv, self.cfg, self.seed * 100 + k, self.device) for k in range(n)]
        return self

    def member_probs(self, X) -> np.ndarray:
        if self.name in ("logreg", "gbm"):
            return self.models[0].predict_proba(X)[:, 1][None, :]
        Xt = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        out = []
        with torch.no_grad():
            if self.name == "mc_dropout":
                m = self.models[0]
                m.train()                                   # dropout active
                for _ in range(self.mc_passes):
                    out.append(torch.sigmoid(m(Xt)).cpu().numpy())
                m.eval()
            else:
                for m in self.models:
                    out.append(torch.sigmoid(m(Xt)).cpu().numpy())
        return np.stack(out)

    def predict(self, X):
        P = self.member_probs(X)
        p = P.mean(0)
        u = P.std(0) if P.shape[0] > 1 else np.full(P.shape[1], np.nan)
        return p, u


def standardise(train: np.ndarray, *others):
    """Train-only z-scoring; NaN -> 0 plus a missing indicator for columns that can be missing."""
    mu = np.nanmean(np.where(np.isfinite(train), train, np.nan), axis=0)
    sd = np.nanstd(np.where(np.isfinite(train), train, np.nan), axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    arrays = (train, *others)
    can_miss = np.any([~np.isfinite(a).all(axis=0) for a in arrays], axis=0)
    res = []
    for a in arrays:
        z = (a - mu) / sd
        miss = ~np.isfinite(z)
        z = np.where(miss, 0.0, np.clip(z, -10, 10))
        res.append(np.concatenate([z, miss[:, can_miss].astype(float)], axis=1))
    return res

"""Temporal Multimodal Transformer (docs/02_MODEL_SPEC.md §1–4).

ECG (1D-ResNet patch tokens + machine-measurement token per recording), clinical
(feature tokenizer, MLP-based embeddings with learned [MISS] tokens) and laboratory/vital
event tokens (item embedding + value MLP + Time2Vec) are enriched by intra-modal
self-attention and inter-modal cross-attention. Outputs per-modality [CLS] embeddings
z_ECG, z_CLIN, z_LAB, a jointly pooled z_JOINT, a joint logit and three auxiliary logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MODALITIES = ("ecg", "clin", "lab")
VARIANT_MODALITIES = {
    "ecg_only": ("ecg",), "clin_only": ("clin",), "lab_only": ("lab",),
    "ecg_clin": ("ecg", "clin"), "ecg_lab": ("ecg", "lab"), "clin_lab": ("clin", "lab"),
}


class Time2Vec(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, d - 1)
        self.proj = nn.Linear(d, d)

    def forward(self, t_hours: torch.Tensor) -> torch.Tensor:
        t = torch.sign(t_hours) * torch.log1p(t_hours.abs())        # compress hours..years
        t = t.unsqueeze(-1)
        return self.proj(torch.cat([self.lin(t), torch.sin(self.per(t))], dim=-1))


class BasicBlock1d(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                     if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.skip(x))


class ECGEncoder(nn.Module):
    """1D-ResNet over (12, T) -> P patch tokens of width d."""

    def __init__(self, d: int, channels: list[int], n_tokens: int):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, channels[0], 15, 2, 7, bias=False),
                                  nn.BatchNorm1d(channels[0]), nn.ReLU(), nn.MaxPool1d(3, 2, 1))
        layers, cin = [], channels[0]
        for i, c in enumerate(channels):
            stride = 1 if i == 0 else 2
            layers += [BasicBlock1d(cin, c, stride), BasicBlock1d(c, c, 1)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(n_tokens)
        self.proj = nn.Linear(cin, d)

    def forward(self, x):                      # (B, 12, T)
        h = self.pool(self.body(self.stem(x)))  # (B, C, P)
        return self.proj(h.transpose(1, 2))    # (B, P, d)


class XBlock(nn.Module):
    """One TMT layer for one modality: self-attn, cross-attn to other modalities, FFN."""

    def __init__(self, d: int, heads: int, ff: int, p: float, cross: bool):
        super().__init__()
        self.n1, self.sa = nn.LayerNorm(d), nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.cross = cross
        if cross:
            self.n2q, self.n2kv = nn.LayerNorm(d), nn.LayerNorm(d)
            self.ca = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.n3 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(p), nn.Linear(ff, d))
        self.drop = nn.Dropout(p)

    def forward(self, h, pad, kv=None, kv_pad=None):
        x = self.n1(h)
        h = h + self.drop(self.sa(x, x, x, key_padding_mask=pad, need_weights=False)[0])
        if self.cross and kv is not None:
            k = self.n2kv(kv)
            h = h + self.drop(self.ca(self.n2q(h), k, k, key_padding_mask=kv_pad, need_weights=False)[0])
        return h + self.drop(self.ff(self.n3(h)))


class TemporalMultimodalTransformer(nn.Module):
    def __init__(self, cfg: dict, n_clin: int, n_items: int, n_meas: int, variant: str = "main"):
        super().__init__()
        m, ecfg = cfg["model"], cfg["ecg"]
        d = m["d_model"]
        self.d, self.variant = d, variant
        self.use_time = not (variant == "no_time" or m["time_encoding"] == "none")
        self.use_cross = variant != "no_cross"
        self.active = VARIANT_MODALITIES.get(variant, MODALITIES)
        self.p_drop = 0.0 if variant == "no_moddrop" else m["modality_dropout"]
        self.ecg_enc = ECGEncoder(d, m["ecg_channels"], m["ecg_patch_tokens"])
        self.meas_proj = nn.Linear(n_meas, d)
        self.role_emb = nn.Embedding(4, d)
        self.clin_w = nn.Parameter(torch.randn(n_clin, d) * 0.02)
        self.clin_b = nn.Parameter(torch.zeros(n_clin, d))
        self.clin_miss = nn.Parameter(torch.randn(n_clin, d) * 0.02)
        self.clin_feat = nn.Parameter(torch.randn(n_clin, d) * 0.02)
        self.item_emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.val_mlp = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.t2v = Time2Vec(d)
        self.type_emb = nn.Embedding(3, d)
        self.cls = nn.Parameter(torch.randn(3, d) * 0.02)
        self.absent = nn.Parameter(torch.randn(3, d) * 0.02)
        ff = m["ff_mult"] * d
        self.layers = nn.ModuleList([
            nn.ModuleDict({mod: XBlock(d, m["n_heads"], ff, m["dropout"], self.use_cross) for mod in MODALITIES})
            for _ in range(m["n_layers"])])
        self.final_norm = nn.ModuleDict({mod: nn.LayerNorm(d) for mod in MODALITIES})
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, m["n_heads"], batch_first=True)
        self.head_joint = nn.Linear(d, 1)
        self.heads = nn.ModuleDict({mod: nn.Linear(d, 1) for mod in MODALITIES})

    # ------------------------------------------------------------------ token builders
    def _time(self, dt):
        return self.t2v(dt) if self.use_time else torch.zeros(*dt.shape, self.d, device=dt.device)

    def _ecg_tokens(self, b):
        B, E = b["ecg_present"].shape
        x = b["ecg"].view(B * E, *b["ecg"].shape[2:])
        tok = self.ecg_enc(x).view(B, E, -1, self.d)                          # (B,E,P,d)
        meas = self.meas_proj(b["ecg_meas"]).unsqueeze(2)                      # (B,E,1,d)
        tok = torch.cat([tok, meas], dim=2)
        tok = tok + (self._time(b["ecg_dt"]) + self.role_emb(b["ecg_role"])).unsqueeze(2)
        P = tok.shape[2]
        pad = (~b["ecg_present"]).unsqueeze(2).expand(B, E, P)
        return tok.reshape(B, E * P, self.d), pad.reshape(B, E * P), b["ecg_present"].any(1)

    def _clin_tokens(self, b):
        x, miss = b["clin_x"], b["clin_miss"]
        tok = x.unsqueeze(-1) * self.clin_w + self.clin_b + self.clin_feat
        tok = torch.where(miss.unsqueeze(-1), self.clin_miss.expand_as(tok), tok)
        pad = torch.zeros(miss.shape, dtype=torch.bool, device=x.device)
        return tok, pad, (~miss).any(1)

    def _lab_tokens(self, b):
        tok = self.item_emb(b["ev_item"]) + self.val_mlp(b["ev_val"]) + self._time(b["ev_dt"])
        return tok, ~b["ev_mask"], b["ev_mask"].any(1)

    def _with_cls(self, i, tok, pad, avail):
        B = tok.shape[0]
        absent_tok = self.absent[i].expand(B, 1, self.d)
        tok = torch.where(avail.view(B, 1, 1), tok, torch.zeros_like(tok))
        pad = pad | ~avail.view(B, 1)
        tok = torch.cat([self.cls[i].expand(B, 1, self.d), absent_tok, tok], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=tok.device),
                         avail.view(B, 1), pad], 1)                            # ABSENT visible only if absent
        return tok + self.type_emb.weight[i], pad

    # ------------------------------------------------------------------ forward
    def forward(self, b: dict, train_moddrop: bool = False) -> dict:
        builders = {"ecg": self._ecg_tokens, "clin": self._clin_tokens, "lab": self._lab_tokens}
        H, PAD, AV = {}, {}, {}
        B = b["y"].shape[0]
        drop = {}
        if train_moddrop and self.p_drop > 0:
            r = torch.rand(B, 3, device=b["y"].device) < self.p_drop
            r[r.all(1)] = False                                                  # never drop all three
            drop = {mod: r[:, i] for i, mod in enumerate(MODALITIES)}
        for i, mod in enumerate(MODALITIES):
            if mod in self.active:
                tok, pad, avail = builders[mod](b)
                if mod in drop:
                    avail = avail & ~drop[mod]
            else:
                tok = torch.zeros(B, 1, self.d, device=b["y"].device)
                pad = torch.ones(B, 1, dtype=torch.bool, device=b["y"].device)
                avail = torch.zeros(B, dtype=torch.bool, device=b["y"].device)
            H[mod], PAD[mod] = self._with_cls(i, tok, pad, avail)
            AV[mod] = avail
        for layer in self.layers:
            new = {}
            for mod in MODALITIES:
                others = [o for o in MODALITIES if o != mod]
                kv = torch.cat([H[o] for o in others], 1)
                kv_pad = torch.cat([PAD[o] for o in others], 1)
                new[mod] = layer[mod](H[mod], PAD[mod], kv, kv_pad)
            H = new
        H = {mod: self.final_norm[mod](H[mod]) for mod in MODALITIES}
        z = {mod: H[mod][:, 0] for mod in MODALITIES}
        all_tok = torch.cat([H[mod] for mod in MODALITIES], 1)
        all_pad = torch.cat([PAD[mod] for mod in MODALITIES], 1)
        zj = self.pool(self.pool_q.expand(B, 1, self.d), all_tok, all_tok, key_padding_mask=all_pad,
                       need_weights=False)[0][:, 0]
        return {"logit": self.head_joint(zj).squeeze(-1),
                "aux": {mod: self.heads[mod](z[mod]).squeeze(-1) for mod in MODALITIES},
                "avail": AV, "z": z, "z_joint": zj}


def loss_fn(out: dict, y: torch.Tensor, cfg: dict, pos_weight: torch.Tensor, active: tuple) -> torch.Tensor:
    t = cfg["train"]

    def bce(logit, target, mask=None):
        if t["loss"] == "focal":
            p = torch.sigmoid(logit)
            ce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
            pt = p * target + (1 - p) * (1 - target)
            l = ce * (1 - pt) ** t["focal_gamma"]
        else:
            l = F.binary_cross_entropy_with_logits(logit, target, pos_weight=pos_weight, reduction="none")
        if mask is not None:
            m = mask.float()
            return (l * m).sum() / m.sum().clamp(min=1)
        return l.mean()

    loss = bce(out["logit"], y)
    aux = [bce(out["aux"][m], y, out["avail"][m]) for m in active]
    return loss + cfg["model"]["aux_loss_weight"] * torch.stack(aux).mean()

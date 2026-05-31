"""
vib_module.py — Variational Information Bottleneck probe.

Implements VIB-Probe §3.2:

    Input:  T ∈ R^{L × H × d_head}  per token (flattened to L*H*d_head)
    Encoder fψ:  MLP   T → h ∈ R^{d_f}
    Posterior:   gψ:    h → (μ, log σ²)  ∈ R^{d_z} × R^{d_z}
    Reparam:     z = μ + σ ⊙ ε,  ε ~ N(0, I)
    Decoder:     w·z + b  → logit  → sigmoid → ŷ ∈ [0, 1]

    Loss   = BCE(y, ŷ) + β · KL(q(z|v) || N(0, I))      (Eq. 10, paper)

    KL closed form (Eq. 12):
        ½ Σ_i [ μ_i² + σ_i² − log σ_i² − 1 ]

We follow the paper's defaults exactly:
  - lr 2e-5, AdamW, weight decay 1e-4
  - bottleneck d_z = 256
  - β linear warm-up to 3e-4
  - At inference, deterministic z = μ (no sampling)

This file is **fully self-contained** — no HF dependencies. The features are
expected pre-computed by `model_utils.extract_features_for_completion` and
saved to disk; this module operates on tensors only.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# VIB module
# ---------------------------------------------------------------------------
class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, activation: nn.Module):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = activation
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(self.ln(x))))
        return x + h


class VIBModule(nn.Module):
    """
    The VIB probe: encoder MLP + Gaussian posterior + linear decoder.

    Args:
        in_dim:        flattened feature dim, = L * H * head_dim
        encoder_dims:  hidden layer sizes of the encoder MLP
        bottleneck_dim: d_z
        use_residual:  add 2 residual blocks at the encoder tail (paper detail)
        layer_norm:    LayerNorm between MLP layers
    """
    def __init__(
        self,
        in_dim: int,
        encoder_dims: List[int],
        bottleneck_dim: int = 256,
        use_residual: bool = True,
        activation: str = "gelu",
        layer_norm: bool = True,
    ):
        super().__init__()
        if not encoder_dims:
            raise ValueError("encoder_dims must be non-empty")
        if bottleneck_dim <= 0:
            raise ValueError("bottleneck_dim must be > 0")

        act_cls = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}[activation]
        self.in_dim = in_dim
        self.bottleneck_dim = bottleneck_dim
        # Stash arch args so save_vib can persist them (load is then unambiguous).
        self._encoder_dims = list(encoder_dims)
        self._use_residual = bool(use_residual)
        self._activation = str(activation)
        self._layer_norm = bool(layer_norm)

        # Encoder MLP
        layers: List[nn.Module] = []
        prev = in_dim
        for d in encoder_dims:
            layers.append(nn.Linear(prev, d))
            if layer_norm:
                layers.append(nn.LayerNorm(d))
            layers.append(act_cls())
            prev = d
        if use_residual:
            layers.append(_ResidualBlock(prev, act_cls()))
            layers.append(_ResidualBlock(prev, act_cls()))
        self.encoder = nn.Sequential(*layers)

        # Variational head: outputs μ and log σ²
        self.fc_mu = nn.Linear(prev, bottleneck_dim)
        self.fc_logvar = nn.Linear(prev, bottleneck_dim)

        # Decoder: simple linear classifier head (binary)
        self.decoder = nn.Linear(bottleneck_dim, 1)

        # Init logvar slightly negative so initial σ ≈ 0.6 (avoid exploding KL)
        with torch.no_grad():
            self.fc_logvar.bias.fill_(-1.0)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    @staticmethod
    def gaussian_kl_to_standard(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Closed form KL( N(μ, σ²) || N(0, I) ) per dim, summed across z dims,
        averaged across batch. Returns scalar.
        """
        # 0.5 * sum( μ² + σ² − log σ² − 1 )
        kl = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0).sum(dim=-1)
        return kl.mean()

    def encode(self, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if v.dim() > 2:
            v = v.flatten(start_dim=1)
        if v.shape[-1] != self.in_dim:
            raise ValueError(
                f"VIB.encode: expected in_dim={self.in_dim}, got {v.shape[-1]}"
            )
        h = self.encoder(v)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        # Clamp logvar to keep KL finite even if a bad init slips through.
        logvar = logvar.clamp(min=-10.0, max=10.0)
        return mu, logvar

    def forward(
        self,
        v: torch.Tensor,
        sample: bool = True,
    ) -> Dict[str, torch.Tensor]:
        mu, logvar = self.encode(v)
        z = self.reparameterize(mu, logvar) if (sample and self.training) else mu
        logit = self.decoder(z).squeeze(-1)
        return {"mu": mu, "logvar": logvar, "z": z, "logit": logit}

    @torch.no_grad()
    def grounding_score(self, v: torch.Tensor) -> torch.Tensor:
        """
        Inference-time deterministic score in [0, 1].

        IMPORTANT — sign convention:
          The probe is trained with label y = 1 for HALLUCINATED samples.
          A "grounding score" should be HIGH when the model is well-grounded.
          Therefore: g = 1 − sigmoid(logit) = sigmoid(−logit) = P(grounded).
        """
        self.eval()
        out = self.forward(v, sample=False)
        return 1.0 - torch.sigmoid(out["logit"])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class VIBTrainResult:
    train_loss: List[float]
    val_auprc: List[float]
    val_auroc: List[float]
    val_bce: List[float]
    val_kl: List[float]
    best_epoch: int
    best_auprc: float


def _binary_metrics(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Compute AUPRC and AUROC. Falls back to a simple impl if sklearn missing."""
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        return (float(average_precision_score(labels, scores)),
                float(roc_auc_score(labels, scores)))
    except ImportError:
        # Lightweight fallback — trapezoidal AUROC, step AUPRC.
        order = np.argsort(-scores)
        labels = labels[order]
        cum_tp = np.cumsum(labels)
        cum_fp = np.cumsum(1 - labels)
        n_pos = max(int(labels.sum()), 1)
        n_neg = max(int(len(labels) - n_pos), 1)
        # AUROC via trapezoid
        tpr = cum_tp / n_pos
        fpr = cum_fp / n_neg
        auroc = float(np.trapz(tpr, fpr))
        # AUPRC
        precision = cum_tp / np.maximum(cum_tp + cum_fp, 1)
        recall = cum_tp / n_pos
        auprc = float(np.trapz(precision, recall))
        return auprc, auroc


def train_vib(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    val_features: torch.Tensor,
    val_labels: torch.Tensor,
    cfg,                                  # VIBConfig
    device: str = "cuda",
    log_every: int = 50,
) -> Tuple[VIBModule, VIBTrainResult]:
    """
    Train the VIB probe on cached features.

    train/val_features: (N, L, H, head_dim) or (N, in_dim) — flattened on the fly.
    train/val_labels:   (N,) of {0, 1} — 1 = hallucinated, 0 = grounded.
    """
    if train_features.dim() > 2:
        in_dim = int(np.prod(train_features.shape[1:]))
    else:
        in_dim = train_features.shape[1]

    if not torch.cuda.is_available() and device == "cuda":
        logger.warning("CUDA not available; falling back to CPU")
        device = "cpu"

    model = VIBModule(
        in_dim=in_dim,
        encoder_dims=cfg.encoder_dims,
        bottleneck_dim=cfg.bottleneck_dim,
        use_residual=cfg.use_residual,
        activation=cfg.activation,
        layer_norm=cfg.layer_norm,
    ).to(device)

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    train_ds = TensorDataset(
        train_features.flatten(start_dim=1).float(),
        train_labels.float(),
    )
    val_ds = TensorDataset(
        val_features.flatten(start_dim=1).float(),
        val_labels.float(),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    result = VIBTrainResult([], [], [], [], [], -1, -1.0)
    global_step = 0

    for epoch in range(cfg.num_epochs):
        # ---- TRAIN ----
        model.train()
        epoch_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb, sample=True)
            bce = F.binary_cross_entropy_with_logits(out["logit"], yb,
                                                    reduction="mean")
            kl = model.gaussian_kl_to_standard(out["mu"], out["logvar"])
            beta = cfg.beta_max * min(1.0, global_step / max(cfg.beta_warmup_steps, 1))
            loss = bce + beta * kl

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            epoch_losses.append(float(loss.detach().cpu()))
            global_step += 1
            if global_step % log_every == 0:
                logger.info("vib step %d  loss %.4f  bce %.4f  kl %.4f  β %.2e",
                            global_step, loss.item(), bce.item(), kl.item(), beta)

        # ---- VAL ----
        model.eval()
        all_logits, all_labels, all_bce, all_kl = [], [], 0.0, 0.0
        n = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb, sample=False)
                bce = F.binary_cross_entropy_with_logits(out["logit"], yb,
                                                        reduction="sum")
                kl = model.gaussian_kl_to_standard(out["mu"], out["logvar"])
                all_logits.append(out["logit"].cpu())
                all_labels.append(yb.cpu())
                all_bce += float(bce.cpu())
                all_kl += float(kl.cpu()) * yb.size(0)
                n += yb.size(0)

        scores = torch.sigmoid(torch.cat(all_logits)).numpy()
        labels = torch.cat(all_labels).numpy()
        auprc, auroc = _binary_metrics(scores, labels)

        result.train_loss.append(float(np.mean(epoch_losses)))
        result.val_auprc.append(auprc)
        result.val_auroc.append(auroc)
        result.val_bce.append(all_bce / max(n, 1))
        result.val_kl.append(all_kl / max(n, 1))

        if auprc > result.best_auprc:
            result.best_auprc = auprc
            result.best_epoch = epoch

        logger.info("epoch %d  train_loss %.4f  val_auprc %.4f  val_auroc %.4f",
                    epoch, result.train_loss[-1], auprc, auroc)

    return model, result


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------
def save_vib(model: VIBModule, path: str, meta: Optional[Dict] = None) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "in_dim": model.in_dim,
        "bottleneck_dim": model.bottleneck_dim,
        # Store full architecture so load can reconstruct without needing
        # the cfg to match exactly (defends against config drift).
        "arch": {
            "encoder_dims": model._encoder_dims,
            "use_residual": model._use_residual,
            "activation": model._activation,
            "layer_norm": model._layer_norm,
        },
        "meta": meta or {},
    }
    torch.save(payload, path)


def load_vib(path: str, encoder_dims: Optional[List[int]] = None,
             use_residual: Optional[bool] = None,
             activation: Optional[str] = None,
             layer_norm: Optional[bool] = None,
             map_location: str = "cpu") -> VIBModule:
    """
    Load a VIB checkpoint. If the payload contains saved arch info (newer
    format), it is used; explicit args override. If the payload is older
    and no args provided, raises a helpful error.
    """
    payload = torch.load(path, map_location=map_location, weights_only=False)
    arch = payload.get("arch", {})
    encoder_dims = encoder_dims if encoder_dims is not None else arch.get("encoder_dims")
    use_residual = use_residual if use_residual is not None else arch.get("use_residual", True)
    activation   = activation   if activation   is not None else arch.get("activation", "gelu")
    layer_norm   = layer_norm   if layer_norm   is not None else arch.get("layer_norm", True)
    if encoder_dims is None:
        raise ValueError(
            "load_vib: encoder_dims not in checkpoint and not provided. "
            "Pass encoder_dims explicitly (older checkpoint format)."
        )
    model = VIBModule(
        in_dim=payload["in_dim"],
        encoder_dims=encoder_dims,
        bottleneck_dim=payload["bottleneck_dim"],
        use_residual=use_residual,
        activation=activation,
        layer_norm=layer_norm,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Self-test — synthetic features with a separable linear signal
# ---------------------------------------------------------------------------
def _selftest():
    # Generate features where label is determined by sign of first dim — VIB
    # should achieve AUPRC > 0.95 on this separable problem.
    torch.manual_seed(0)
    np.random.seed(0)
    N_train, N_val = 800, 200
    L, H, D = 4, 4, 8       # in_dim = 128
    # Create a "signal": positive label iff feature[..., 0, 0, 0] > 0
    train_feats = torch.randn(N_train, L, H, D)
    val_feats = torch.randn(N_val, L, H, D)
    train_labels = (train_feats[:, 0, 0, 0] > 0).long()
    val_labels = (val_feats[:, 0, 0, 0] > 0).long()

    class _Cfg:
        encoder_dims = [64, 32]
        bottleneck_dim = 16
        use_residual = True
        activation = "gelu"
        layer_norm = True
        lr = 1e-3
        weight_decay = 1e-4
        batch_size = 64
        num_epochs = 5
        beta_max = 1e-4
        beta_warmup_steps = 50

    model, result = train_vib(
        train_features=train_feats,
        train_labels=train_labels,
        val_features=val_feats,
        val_labels=val_labels,
        cfg=_Cfg(),
        device="cpu",
        log_every=10000,
    )
    print(f"vib_module self-test: best_auprc={result.best_auprc:.3f} "
          f"best_auroc={max(result.val_auroc):.3f}", flush=True)
    assert result.best_auprc > 0.85, (
        f"VIB failed to learn separable problem; auprc={result.best_auprc:.3f}"
    )

    # KL closed-form sanity: for μ=0, σ²=1 the KL should be 0
    mu = torch.zeros(2, 4)
    logvar = torch.zeros(2, 4)
    kl = VIBModule.gaussian_kl_to_standard(mu, logvar)
    assert abs(kl.item()) < 1e-6, f"KL of N(0,I)||N(0,I) should be 0, got {kl}"
    print("vib_module self-test: KL closed form OK", flush=True)

    # Grounding-score sign convention: high logit → low grounding score.
    high_logit_input = torch.randn(2, 128) * 100
    model_low = VIBModule(in_dim=128, encoder_dims=[16], bottleneck_dim=8,
                          use_residual=False, layer_norm=False)
    # Rig the decoder bias to produce a strong positive logit → label 1 (hallucinated)
    with torch.no_grad():
        model_low.decoder.bias.fill_(10.0)
        model_low.decoder.weight.zero_()
    g = model_low.grounding_score(torch.randn(3, 128))
    assert (g < 0.05).all(), f"high logit should give low grounding score; got {g}"
    print("vib_module self-test: grounding score sign convention OK", flush=True)

    # Save/load round-trip
    import tempfile, os as _os
    with tempfile.TemporaryDirectory() as td:
        p = _os.path.join(td, "v.pt")
        save_vib(model, p, meta={"hello": "world"})
        m2 = load_vib(p, encoder_dims=_Cfg.encoder_dims,
                      use_residual=True, activation="gelu", layer_norm=True)
        # Check decoder weights match
        v = torch.randn(2, model.in_dim)
        with torch.no_grad():
            o1 = model(v, sample=False)["logit"]
            o2 = m2(v, sample=False)["logit"]
        assert torch.allclose(o1, o2, atol=1e-5), "save/load round-trip broke"
    print("vib_module self-test: save/load round-trip OK", flush=True)


if __name__ == "__main__":
    _selftest()

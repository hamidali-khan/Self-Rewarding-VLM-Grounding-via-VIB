"""tests/integration_test.py — cross-module data-flow validation.

Simulates one full VIB-reward call without loading a 4 GB VLM:
  1. Build a toy model that mimics the Qwen2.5-VL attribute path.
  2. Build a tiny VIB module sized for the toy attention dims.
  3. Run AttentionExtractor + extract_features_for_completion-style flow.
  4. Verify shapes, types, and that VIB.grounding_score returns valid g ∈ [0,1].

This catches API drift between modules even when GPU isn't available.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn

from model_utils import AttentionExtractor, _get_decoder_layers
from vib_module import VIBModule

print("--- integration test ---")

# 1. Toy model with Qwen2.5-VL attribute path
class _Attn(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
    def forward(self, x): return self.o_proj(x)

class _Layer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.self_attn = _Attn(hidden)
    def forward(self, x): return self.self_attn(x)

class _LangModel(nn.Module):
    def __init__(self, hidden, n_layers):
        super().__init__()
        self.layers = nn.ModuleList([_Layer(hidden) for _ in range(n_layers)])
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x

class _MM(nn.Module):
    def __init__(self, hidden, n_layers):
        super().__init__()
        self.language_model = _LangModel(hidden, n_layers)
    def forward(self, x): return self.language_model(x)

class _ToyVLM(nn.Module):
    def __init__(self, hidden, n_layers):
        super().__init__()
        self.model = _MM(hidden, n_layers)
    def forward(self, **kwargs):
        x = kwargs.get("input_embeds", torch.randn(2, 5, hidden))
        return self.model(x)

B, T, L, H, D = 2, 5, 4, 4, 8
hidden = H * D
toy = _ToyVLM(hidden=hidden, n_layers=L)

# Step 1: confirm decoder-layer locator works on Qwen-style path
layers = _get_decoder_layers(toy)
assert len(layers) == L
print(f"[1/4] decoder layers located: L={L}")

# Step 2: capture features
extractor = AttentionExtractor(toy)
x = torch.randn(B, T, hidden)
with extractor.capture():
    _ = toy.model.language_model(x)   # direct decoder call (toy doesn't take **kwargs cleanly)
positions = torch.tensor([T - 1, T - 2])
feats = extractor.gather(positions, num_heads=H, head_dim=D)
assert feats.tensor.shape == (B, L, H, D)
print(f"[2/4] features captured: {tuple(feats.tensor.shape)}")

# Step 3: build a VIB sized to the toy and run grounding_score
in_dim = L * H * D
vib = VIBModule(
    in_dim=in_dim,
    encoder_dims=[16, 8],
    bottleneck_dim=4,
    use_residual=False,
    activation="gelu",
    layer_norm=True,
)
vib.eval()
g = vib.grounding_score(feats.tensor)
assert g.shape == (B,)
assert ((g >= 0) & (g <= 1)).all()
print(f"[3/4] VIB grounding_score: shape {tuple(g.shape)}, range [{g.min():.3f}, {g.max():.3f}]")

# Step 4: VIB save/load with auto-recovered encoder_dims
import tempfile
from vib_module import save_vib, load_vib
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "v.pt")
    save_vib(vib, p, meta={"src": "integration_test"})
    vib2 = load_vib(p)  # encoder_dims auto-recovered from payload
    g2 = vib2.grounding_score(feats.tensor)
    assert torch.allclose(g, g2, atol=1e-5)
print(f"[4/4] VIB save/load round-trip with auto encoder_dims: g matches")

print("\nALL INTEGRATION CHECKS PASSED.")

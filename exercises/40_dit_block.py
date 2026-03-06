#
# # 🔴 Hard: DiT Block (Diffusion Transformer Block)
#
# Implement a **DiT Block** — the core building block of Diffusion Transformers used in image generation models like Stable Diffusion 3.
#
# ### Architecture (adaLN-Zero)
# ```
# shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = adaLN(c)
# x = x + gate_msa * self_attention(modulate(ln(x), shift_msa, scale_msa))
# x = x + gate_mlp * mlp(modulate(ln(x), shift_mlp, scale_mlp))
# ```
#
# ### Signature
# ```python
# class DiTBlock(nn.Module):
#     def __init__(self, d_model: int, num_heads: int, mlp_ratio: float = 4.0): ...
#     def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor: ...
# ```
#
# ### Requirements
# - `x`: input tokens (batch, seq_len, d_model)
# - `c`: conditioning vector (batch, d_cond) — e.g., timestep + class embedding
# - `self.adaLN_modulation`: MLP that outputs 6 * d_model parameters
# - Adaptive Layer Norm (adaLN-Zero): modulate(norm(x), shift, scale) = norm(x) * (1 + scale) + shift
# - Self-attention with multi-head attention
# - MLP with hidden_dim = mlp_ratio * d_model
# - Gate mechanism: multiply attention/MLP output by learned gate before residual
#
# ### Key Concepts
# - Conditioning via adaptive normalization (different from standard LayerNorm)
# - Zero initialization for gates (start with identity mapping)
# - Used in DiT, Stable Diffusion 3, Sora

import torch
import torch.nn as nn
import math

# ✏️ YOUR IMPLEMENTATION HERE

class DiTBlock(nn.Module):
    def __init__(self, d_model, num_heads, mlp_ratio=4.0):
        super().__init__()
        # TODO: Initialize layers
        # - self.norm1, self.norm2: LayerNorm
        # - self.attn: Multi-head self-attention
        # - self.mlp: MLP with hidden_dim = mlp_ratio * d_model
        # - self.adaLN_modulation: Linear(d_cond, 6 * d_model)
        pass

    def forward(self, x, c):
        # x: (batch, seq_len, d_model)
        # c: (batch, d_cond)
        # TODO: Implement adaLN-Zero conditioning
        pass

# 测试代码（可选）
# 🧪 Debug
torch.manual_seed(0)
block = DiTBlock(d_model=256, num_heads=8)
x = torch.randn(2, 16, 256)  # batch=2, seq_len=16, d_model=256
c = torch.randn(2, 128)       # batch=2, d_cond=128
out = block(x, c)
print("Input shape: ", x.shape)
print("Condition shape:", c.shape)
print("Output shape:", out.shape)
print("Is nn.Module?", isinstance(block, nn.Module))
print("Params:", sum(p.numel() for p in block.parameters()))

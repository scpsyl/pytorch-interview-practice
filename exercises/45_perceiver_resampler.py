#
# # 🔴 Hard: Perceiver Resampler
#
# Implement **Perceiver Resampler** — used in Flamingo and other vision-language models to compress variable-length visual features into fixed-length latents.
#
# ### Architecture
# ```
# latents = learnable_queries  # (num_latents, dim)
# for layer in layers:
#     latents = latents + cross_attention(latents, visual_features)
#     latents = latents + feedforward(latents)
# ```
#
# ### Signature
# ```python
# class PerceiverResampler(nn.Module):
#     def __init__(self, dim: int, num_latents: int, num_heads: int, num_layers: int): ...
#     def forward(self, visual_features: torch.Tensor) -> torch.Tensor: ...
# ```
#
# ### Requirements
# - `visual_features`: (batch, num_tokens, dim) — variable length
# - `latents`: (num_latents, dim) — learnable, fixed length
# - Cross-attention: latents attend to visual_features
# - Self-attention on latents (optional, but recommended)
# - Output: (batch, num_latents, dim) — fixed length
# - Used in Flamingo, BLIP-2, Qwen-VL

import torch
import torch.nn as nn
import math

# ✏️ YOUR IMPLEMENTATION HERE

class PerceiverResampler(nn.Module):
    def __init__(self, dim, num_latents, num_heads, num_layers):
        super().__init__()
        # TODO: Initialize components
        # - self.latents: nn.Parameter(num_latents, dim)
        # - Cross-attention layers
        # - Feedforward layers
        # - LayerNorm layers
        pass

    def forward(self, visual_features):
        # visual_features: (batch, num_tokens, dim)
        # Returns: (batch, num_latents, dim)
        pass

# 测试代码（可选）
# 🧪 Debug
torch.manual_seed(0)
resampler = PerceiverResampler(dim=768, num_latents=64, num_heads=8, num_layers=2)

# Variable length inputs
x1 = torch.randn(2, 196, 768)  # 14x14 patches
x2 = torch.randn(2, 256, 768)  # 16x16 patches

out1 = resampler(x1)
out2 = resampler(x2)

print("Input 1 shape:", x1.shape)
print("Input 2 shape:", x2.shape)
print("Output 1 shape:", out1.shape)
print("Output 2 shape:", out2.shape)
print("Both outputs have same shape?", out1.shape == out2.shape)

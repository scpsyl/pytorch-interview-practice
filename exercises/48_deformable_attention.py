#
# # 🔴 Hard: Deformable Attention
#
# Implement **Deformable Attention** — efficient attention mechanism used in Deformable DETR and other vision models.
#
# ### Key Idea
# Instead of attending to all positions, learn offsets to sample a small set of key positions:
# $$\text{DeformAttn}(q, x) = \sum_{k=1}^{K} A_k \cdot W_v \cdot x(p + \Delta p_k)$$
#
# ### Signature
# ```python
# class DeformableAttention(nn.Module):
#     def __init__(self, d_model: int, num_heads: int, num_points: int = 4): ...
#     def forward(self, query: Tensor, value: Tensor, reference_points: Tensor) -> Tensor: ...
# ```
#
# ### Requirements
# - `query`: (batch, num_queries, d_model)
# - `value`: (batch, H, W, d_model) — spatial feature map
# - `reference_points`: (batch, num_queries, 2) — normalized [0, 1] coordinates
# - Learn offsets: (batch, num_queries, num_heads, num_points, 2)
# - Learn attention weights: (batch, num_queries, num_heads, num_points)
# - Sample features at offset positions using bilinear interpolation
# - Used in Deformable DETR, DAB-DETR, embodied AI models

import torch
import torch.nn as nn
import torch.nn.functional as F

# ✏️ YOUR IMPLEMENTATION HERE

class DeformableAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_points=4):
        super().__init__()
        # TODO: Initialize layers
        # - Offset prediction network
        # - Attention weight prediction network
        # - Value projection
        # - Output projection
        pass

    def forward(self, query, value, reference_points):
        # query: (batch, num_queries, d_model)
        # value: (batch, H, W, d_model)
        # reference_points: (batch, num_queries, 2)
        # Returns: (batch, num_queries, d_model)
        pass

# 测试代码（可选）
# 🧪 Debug
torch.manual_seed(0)
attn = DeformableAttention(d_model=256, num_heads=8, num_points=4)

query = torch.randn(2, 100, 256)  # 100 object queries
value = torch.randn(2, 32, 32, 256)  # 32x32 feature map
reference_points = torch.rand(2, 100, 2)  # Random reference points

out = attn(query, value, reference_points)
print("Query shape:", query.shape)
print("Value shape:", value.shape)
print("Reference points shape:", reference_points.shape)
print("Output shape:", out.shape)
print("Is nn.Module?", isinstance(attn, nn.Module))

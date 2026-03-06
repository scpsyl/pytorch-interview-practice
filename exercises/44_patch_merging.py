#
# # 🟠 Medium: Patch Merging (Swin Transformer)
#
# Implement **patch merging** from Swin Transformer — downsampling operation that reduces spatial resolution while increasing channels.
#
# ### Operation
# ```
# Input:  (H, W, C)
# Split into 2x2 patches: 4 groups of (H/2, W/2, C)
# Concatenate: (H/2, W/2, 4C)
# Linear projection: (H/2, W/2, 2C)
# ```
#
# ### Signature
# ```python
# class PatchMerging(nn.Module):
#     def __init__(self, dim: int): ...
#     def forward(self, x: torch.Tensor) -> torch.Tensor: ...
# ```
#
# ### Requirements
# - Input: (batch, H, W, C) — note: channels last format
# - Output: (batch, H/2, W/2, 2C)
# - Merge 2x2 neighboring patches
# - Linear layer to reduce 4C -> 2C
# - LayerNorm before linear
# - Used in Swin Transformer for hierarchical features

import torch
import torch.nn as nn

# ✏️ YOUR IMPLEMENTATION HERE

class PatchMerging(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # TODO: Initialize LayerNorm and Linear
        # - self.norm: LayerNorm(4 * dim)
        # - self.reduction: Linear(4 * dim, 2 * dim)
        pass

    def forward(self, x):
        # x: (batch, H, W, C)
        # Returns: (batch, H/2, W/2, 2C)
        pass

# 测试代码（可选）
# 🧪 Debug
merge = PatchMerging(dim=96)
x = torch.randn(2, 56, 56, 96)  # batch=2, H=56, W=56, C=96
out = merge(x)
print("Input shape: ", x.shape)
print("Output shape:", out.shape)
print("Expected:     torch.Size([2, 28, 28, 192])")
print("Params:", sum(p.numel() for p in merge.parameters()))

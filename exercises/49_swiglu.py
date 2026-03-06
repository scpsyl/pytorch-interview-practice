#
# # 🟠 Medium: SwiGLU Activation
#
# Implement **SwiGLU** activation function — gated activation used in LLaMA, PaLM, and other modern LLMs.
#
# ### Formula
# $$\text{SwiGLU}(x, W, V, b, c) = \text{Swish}(xW + b) \odot (xV + c)$$
# $$\text{Swish}(x) = x \cdot \sigma(x) = x \cdot \frac{1}{1 + e^{-x}}$$
#
# ### Signature
# ```python
# class SwiGLU(nn.Module):
#     def __init__(self, dim: int, hidden_dim: int): ...
#     def forward(self, x: torch.Tensor) -> torch.Tensor: ...
# ```
#
# ### Requirements
# - Two parallel linear projections: W and V
# - Apply Swish (SiLU) to first projection
# - Element-wise multiply with second projection
# - Used in LLaMA, PaLM, GLM-130B
# - More efficient than standard GELU MLP

import torch
import torch.nn as nn
import torch.nn.functional as F

# ✏️ YOUR IMPLEMENTATION HERE

class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        # TODO: Initialize two linear layers
        # - self.w: Linear(dim, hidden_dim)
        # - self.v: Linear(dim, hidden_dim)
        pass

    def forward(self, x):
        # x: (batch, seq_len, dim)
        # Returns: (batch, seq_len, hidden_dim)
        pass

# 测试代码（可选）
# 🧪 Debug
swiglu = SwiGLU(dim=512, hidden_dim=2048)
x = torch.randn(2, 128, 512)  # batch=2, seq_len=128, dim=512
out = swiglu(x)
print("Input shape: ", x.shape)
print("Output shape:", out.shape)
print("Expected:     torch.Size([2, 128, 2048])")
print("Params:", sum(p.numel() for p in swiglu.parameters()))

# Compare with standard GELU
gelu_mlp = nn.Sequential(
    nn.Linear(512, 2048),
    nn.GELU()
)
print("\nSwiGLU params:", sum(p.numel() for p in swiglu.parameters()))
print("GELU MLP params:", sum(p.numel() for p in gelu_mlp.parameters()))

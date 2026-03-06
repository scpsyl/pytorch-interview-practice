#
# # 🟠 Medium: Rotary Embedding 2D (for Vision)
#
# Implement **2D Rotary Position Embedding (RoPE)** — extension of RoPE for 2D spatial data (images).
#
# ### Formula
# For 2D position (h, w), split features into (x, y) components and apply:
# $$\text{RoPE}_{2D}(x, h, w) = \text{RoPE}(x_{1:d/2}, h) \oplus \text{RoPE}(x_{d/2:d}, w)$$
#
# ### Signature
# ```python
# def apply_rope_2d(
#     q: torch.Tensor,  # (batch, num_heads, H, W, head_dim)
#     k: torch.Tensor,  # (batch, num_heads, H, W, head_dim)
# ) -> tuple[torch.Tensor, torch.Tensor]:
#     ...
# ```
#
# ### Requirements
# - Split head_dim into two halves
# - First half: apply RoPE based on height position
# - Second half: apply RoPE based on width position
# - Used in vision models with relative position encoding
# - Must preserve gradient flow

import torch
import math

# ✏️ YOUR IMPLEMENTATION HERE

def apply_rope_2d(q, k):
    """
    Apply 2D rotary position embedding.

    Args:
        q: (batch, num_heads, H, W, head_dim)
        k: (batch, num_heads, H, W, head_dim)

    Returns:
        q_rope, k_rope with same shape
    """
    pass

# 测试代码（可选）
# 🧪 Debug
torch.manual_seed(42)
batch, num_heads, H, W, head_dim = 2, 8, 14, 14, 64
q = torch.randn(batch, num_heads, H, W, head_dim)
k = torch.randn(batch, num_heads, H, W, head_dim)

q_rope, k_rope = apply_rope_2d(q, k)

print("Input Q shape:", q.shape)
print("Input K shape:", k.shape)
print("Output Q shape:", q_rope.shape)
print("Output K shape:", k_rope.shape)
print("Q changed?", not torch.allclose(q, q_rope))
print("K changed?", not torch.allclose(k, k_rope))

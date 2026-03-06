#
# # 🔴 Hard: Cross-Attention with Projection (CLIP-style)
#
# Implement **cross-attention with learned projections** used in vision-language models like CLIP and Stable Diffusion.
#
# ### Architecture
# ```
# Q = image_features @ W_q
# K = text_features @ W_k
# V = text_features @ W_v
# attention = softmax(Q @ K^T / sqrt(d)) @ V
# ```
#
# ### Signature
# ```python
# class CLIPCrossAttention(nn.Module):
#     def __init__(self, image_dim: int, text_dim: int, num_heads: int): ...
#     def forward(self, image_features: Tensor, text_features: Tensor) -> Tensor: ...
# ```
#
# ### Requirements
# - `image_features`: (batch, num_patches, image_dim)
# - `text_features`: (batch, num_tokens, text_dim)
# - Project image to Q, text to K and V
# - Multi-head attention with num_heads
# - Output: (batch, num_patches, image_dim)
# - Used in CLIP, Stable Diffusion, Flamingo

import torch
import torch.nn as nn
import math

# ✏️ YOUR IMPLEMENTATION HERE

class CLIPCrossAttention(nn.Module):
    def __init__(self, image_dim, text_dim, num_heads):
        super().__init__()
        # TODO: Initialize projection layers
        # - W_q: project image_dim to d_model
        # - W_k, W_v: project text_dim to d_model
        # - W_o: output projection
        pass

    def forward(self, image_features, text_features):
        # image_features: (batch, num_patches, image_dim)
        # text_features: (batch, num_tokens, text_dim)
        # Returns: (batch, num_patches, image_dim)
        pass

# 测试代码（可选）
# 🧪 Debug
torch.manual_seed(42)
attn = CLIPCrossAttention(image_dim=768, text_dim=512, num_heads=8)
image_feat = torch.randn(2, 196, 768)  # batch=2, 14x14 patches, dim=768
text_feat = torch.randn(2, 77, 512)     # batch=2, 77 tokens, dim=512

out = attn(image_feat, text_feat)
print("Image features shape:", image_feat.shape)
print("Text features shape:", text_feat.shape)
print("Output shape:", out.shape)
print("Is nn.Module?", isinstance(attn, nn.Module))

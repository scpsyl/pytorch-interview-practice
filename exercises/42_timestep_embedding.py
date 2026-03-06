#
# # 🟠 Medium: Timestep Embedding
#
# Implement **sinusoidal timestep embedding** used in diffusion models to encode the denoising timestep.
#
# ### Formula
# $$\text{emb}[2i] = \sin(t / 10000^{2i/d})$$
# $$\text{emb}[2i+1] = \cos(t / 10000^{2i/d})$$
#
# ### Signature
# ```python
# def timestep_embedding(
#     timesteps: torch.Tensor,  # (batch,) - integer timesteps
#     dim: int,                  # embedding dimension
#     max_period: int = 10000
# ) -> torch.Tensor:            # (batch, dim)
#     ...
# ```
#
# ### Requirements
# - Similar to positional encoding in Transformers, but for scalar timesteps
# - Even indices use sin, odd indices use cos
# - Used in U-Net and DiT to condition on diffusion timestep
# - Must handle batch of timesteps

import torch
import math

# ✏️ YOUR IMPLEMENTATION HERE

def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.

    Args:
        timesteps: (batch,) integer timesteps
        dim: embedding dimension
        max_period: maximum period for sinusoids

    Returns:
        (batch, dim) embeddings
    """
    pass

# 测试代码（可选）
# 🧪 Debug
t = torch.tensor([0, 100, 500, 999])
emb = timestep_embedding(t, dim=128)
print("Timesteps:", t)
print("Embedding shape:", emb.shape)
print("Embedding range:", emb.min().item(), "to", emb.max().item())

# Check that different timesteps give different embeddings
t1 = torch.tensor([100])
t2 = torch.tensor([101])
emb1 = timestep_embedding(t1, dim=128)
emb2 = timestep_embedding(t2, dim=128)
print("\nEmbedding difference:", (emb1 - emb2).abs().mean().item())

#
# # 🟠 Medium: DDPM Noise Schedule
#
# Implement the **DDPM (Denoising Diffusion Probabilistic Models)** noise schedule — the core of diffusion models.
#
# ### Forward Process
# $$q(x_t | x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t} x_0, (1 - \bar{\alpha}_t) I)$$
#
# ### Signature
# ```python
# def ddpm_noise_schedule(
#     timesteps: int = 1000,
#     beta_start: float = 0.0001,
#     beta_end: float = 0.02
# ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#     """
#     Returns:
#         betas: (timesteps,) - variance schedule
#         alphas_cumprod: (timesteps,) - cumulative product of (1 - beta)
#         sqrt_alphas_cumprod: (timesteps,) - sqrt of alphas_cumprod
#     """
# ```
#
# ### Requirements
# - Linear schedule: beta_t linearly increases from beta_start to beta_end
# - alpha_t = 1 - beta_t
# - alphas_cumprod[t] = product of alpha_0 to alpha_t
# - Used for adding noise: x_t = sqrt(alphas_cumprod[t]) * x_0 + sqrt(1 - alphas_cumprod[t]) * noise

import torch

# ✏️ YOUR IMPLEMENTATION HERE

def ddpm_noise_schedule(timesteps=1000, beta_start=0.0001, beta_end=0.02):
    """Compute DDPM noise schedule"""
    pass  # Return betas, alphas_cumprod, sqrt_alphas_cumprod

def add_noise(x0, t, noise, alphas_cumprod):
    """Add noise to x0 at timestep t"""
    # x0: (batch, ...)
    # t: (batch,) - timestep indices
    # noise: (batch, ...) - Gaussian noise
    # alphas_cumprod: (timesteps,)
    pass

# 测试代码（可选）
# 🧪 Debug
betas, alphas_cumprod, sqrt_alphas_cumprod = ddpm_noise_schedule(timesteps=1000)
print("Betas shape:", betas.shape)
print("Alphas_cumprod shape:", alphas_cumprod.shape)
print("Beta range:", betas.min().item(), "to", betas.max().item())
print("Alphas_cumprod range:", alphas_cumprod.min().item(), "to", alphas_cumprod.max().item())

# Test adding noise
x0 = torch.randn(4, 3, 32, 32)
t = torch.tensor([0, 250, 500, 999])
noise = torch.randn_like(x0)
xt = add_noise(x0, t, noise, alphas_cumprod)
print("\nNoisy image shape:", xt.shape)

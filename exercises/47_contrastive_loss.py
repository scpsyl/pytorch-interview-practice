#
# # 🟠 Medium: Contrastive Loss (CLIP-style)
#
# Implement **contrastive loss** used in CLIP and other vision-language models for aligning image and text embeddings.
#
# ### Formula
# $$\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \left[ \log \frac{\exp(s_{ii} / \tau)}{\sum_{j=1}^{N} \exp(s_{ij} / \tau)} + \log \frac{\exp(s_{ii} / \tau)}{\sum_{j=1}^{N} \exp(s_{ji} / \tau)} \right]$$
#
# where $s_{ij} = \text{sim}(I_i, T_j)$ is the cosine similarity between image $i$ and text $j$.
#
# ### Signature
# ```python
# def contrastive_loss(
#     image_embeds: torch.Tensor,  # (batch, dim)
#     text_embeds: torch.Tensor,   # (batch, dim)
#     temperature: float = 0.07
# ) -> torch.Tensor:
#     ...
# ```
#
# ### Requirements
# - Normalize embeddings to unit vectors
# - Compute similarity matrix: image_embeds @ text_embeds.T
# - Apply temperature scaling
# - Symmetric loss: image-to-text + text-to-image
# - Used in CLIP, ALIGN, BLIP

import torch
import torch.nn.functional as F

# ✏️ YOUR IMPLEMENTATION HERE

def contrastive_loss(image_embeds, text_embeds, temperature=0.07):
    """
    Compute contrastive loss for image-text pairs.

    Args:
        image_embeds: (batch, dim) - image embeddings
        text_embeds: (batch, dim) - text embeddings
        temperature: temperature scaling factor

    Returns:
        scalar loss
    """
    pass

# 测试代码（可选）
# 🧪 Debug
torch.manual_seed(42)
batch_size = 8
dim = 512

# Simulate matched pairs (diagonal should have high similarity)
image_embeds = torch.randn(batch_size, dim)
text_embeds = image_embeds + 0.1 * torch.randn(batch_size, dim)  # Similar to images

loss = contrastive_loss(image_embeds, text_embeds, temperature=0.07)
print("Loss:", loss.item())
print("Loss should be low for matched pairs")

# Test with random pairs (should have higher loss)
random_text = torch.randn(batch_size, dim)
loss_random = contrastive_loss(image_embeds, random_text, temperature=0.07)
print("\nLoss with random pairs:", loss_random.item())
print("Loss should be higher for random pairs")

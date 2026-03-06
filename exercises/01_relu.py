#
# # 🟢 Easy: Implement ReLU
#
# Implement the **ReLU** (Rectified Linear Unit) activation function from scratch.
#
# $$\text{ReLU}(x) = \max(0, x)$$
#
# ### Signature
# ```python
# def relu(x: torch.Tensor) -> torch.Tensor:
#     ...
# ```
#
# ### Rules
# - Do **NOT** use `torch.relu`, `F.relu`, `torch.clamp`, or any built-in activation
# - Must support autograd (gradients should flow back)
#
# ### Example
# ```
# Input:  tensor([-2., -1., 0., 1., 2.])
# Output: tensor([ 0.,  0., 0., 1., 2.])
# ```

import torch

# ✏️ YOUR IMPLEMENTATION HERE

def relu(x: torch.Tensor) -> torch.Tensor:
    pass  # Replace this


# 测试代码（可选）
# 🧪 Test your implementation (feel free to add more debug prints)
x = torch.tensor([-2., -1., 0., 1., 2.])
print("Input: ", x)
print("Output:", relu(x))
print("Shape: ", relu(x).shape)

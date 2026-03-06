"""
示例：如何使用 TorchCode 练习文件

这个文件展示了如何使用转换后的 Python 练习文件。
"""

import torch
import torch.nn as nn

# ============================================================
# 示例 1: 实现简单的 ReLU 函数
# ============================================================

def relu(x: torch.Tensor) -> torch.Tensor:
    """
    实现 ReLU 激活函数
    ReLU(x) = max(0, x)
    """
    # 方法 1: 使用 torch.maximum
    return torch.maximum(x, torch.zeros_like(x))

    # 方法 2: 使用条件运算
    # return torch.where(x > 0, x, torch.zeros_like(x))

    # 方法 3: 使用 clamp（但题目可能禁止）
    # return x.clamp(min=0)


# 测试 ReLU
if __name__ == "__main__":
    print("=" * 60)
    print("示例 1: ReLU 函数")
    print("=" * 60)

    x = torch.tensor([-2., -1., 0., 1., 2.])
    print(f"输入: {x}")
    print(f"输出: {relu(x)}")
    print(f"形状: {relu(x).shape}")

    # 验证梯度
    x_grad = torch.tensor([-2., -1., 0., 1., 2.], requires_grad=True)
    y = relu(x_grad)
    loss = y.sum()
    loss.backward()
    print(f"梯度: {x_grad.grad}")
    print()


# ============================================================
# 示例 2: 实现 Softmax 函数
# ============================================================

def my_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    实现 Softmax 函数（数值稳定版本）
    softmax(x) = exp(x) / sum(exp(x))
    """
    # 数值稳定技巧：减去最大值
    x_max = x.max(dim=dim, keepdim=True)[0]
    x_shifted = x - x_max
    exp_x = torch.exp(x_shifted)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


# 测试 Softmax
if __name__ == "__main__":
    print("=" * 60)
    print("示例 2: Softmax 函数")
    print("=" * 60)

    x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    print(f"输入:\n{x}")
    print(f"输出:\n{my_softmax(x, dim=1)}")
    print(f"每行和: {my_softmax(x, dim=1).sum(dim=1)}")
    print()


# ============================================================
# 示例 3: 实现简单的线性层
# ============================================================

class SimpleLinear(nn.Module):
    """
    实现简单的线性层
    y = xW^T + b
    """
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Kaiming 初始化
        nn.init.kaiming_uniform_(self.weight, a=0, mode='fan_in')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, in_features)
        # weight: (out_features, in_features)
        # 使用 @ 运算符进行矩阵乘法
        return x @ self.weight.t() + self.bias


# 测试线性层
if __name__ == "__main__":
    print("=" * 60)
    print("示例 3: 线性层")
    print("=" * 60)

    layer = SimpleLinear(4, 2)
    x = torch.randn(3, 4)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {layer(x).shape}")
    print(f"权重形状: {layer.weight.shape}")
    print(f"偏置形状: {layer.bias.shape}")
    print()


# ============================================================
# 示例 4: 实现 Scaled Dot-Product Attention
# ============================================================

def scaled_dot_product_attention(Q, K, V):
    """
    实现缩放点积注意力
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
    """
    # Q: (batch, seq_q, d_k)
    # K: (batch, seq_k, d_k)
    # V: (batch, seq_k, d_v)

    d_k = Q.size(-1)

    # 计算注意力分数: (batch, seq_q, seq_k)
    scores = torch.bmm(Q, K.transpose(1, 2)) / (d_k ** 0.5)

    # 应用 softmax
    attn_weights = torch.softmax(scores, dim=-1)

    # 加权求和: (batch, seq_q, d_v)
    output = torch.bmm(attn_weights, V)

    return output


# 测试注意力机制
if __name__ == "__main__":
    print("=" * 60)
    print("示例 4: Scaled Dot-Product Attention")
    print("=" * 60)

    torch.manual_seed(42)
    Q = torch.randn(2, 4, 8)  # batch=2, seq_q=4, d_k=8
    K = torch.randn(2, 4, 8)  # batch=2, seq_k=4, d_k=8
    V = torch.randn(2, 4, 8)  # batch=2, seq_k=4, d_v=8

    out = scaled_dot_product_attention(Q, K, V)
    print(f"Q 形状: {Q.shape}")
    print(f"K 形状: {K.shape}")
    print(f"V 形状: {V.shape}")
    print(f"输出形状: {out.shape}")
    print(f"有 NaN? {torch.isnan(out).any().item()}")
    print(f"有 Inf? {torch.isinf(out).any().item()}")
    print()


# ============================================================
# 使用技巧
# ============================================================

print("=" * 60)
print("使用技巧")
print("=" * 60)
print("""
1. 调试技巧：
   - 打印张量形状：print(f"Shape: {x.shape}")
   - 检查数值：print(f"Min: {x.min()}, Max: {x.max()}")
   - 验证梯度：x.requires_grad = True, loss.backward()

2. 常用操作：
   - 矩阵乘法：torch.bmm(A, B) 或 A @ B
   - 转置：x.transpose(1, 2) 或 x.t()
   - 维度操作：x.unsqueeze(0), x.squeeze()
   - 拼接：torch.cat([x, y], dim=1)

3. 数值稳定性：
   - Softmax: 减去最大值
   - Log-Softmax: 使用 logsumexp
   - 除法: 添加小的 epsilon

4. 学习建议：
   - 先理解数学公式
   - 画出张量形状变化
   - 从简单例子开始测试
   - 对比 PyTorch 官方实现

5. 常见错误：
   - 形状不匹配：仔细检查每一步的形状
   - 维度错误：注意 batch 维度
   - 梯度消失：检查数值范围
   - 内存溢出：使用 .detach() 或 with torch.no_grad()
""")

print("\n开始你的 PyTorch 练习之旅吧！🔥")

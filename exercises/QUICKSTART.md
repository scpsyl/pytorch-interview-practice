# 快速开始指南

## 🎯 开始练习

### 方法 1：直接运行单个文件

```bash
# 进入 exercises 目录
cd exercises

# 选择一个题目，比如 ReLU
# 用你喜欢的编辑器打开
vim 01_relu.py

# 实现函数后，运行测试
python 01_relu.py
```

### 方法 2：使用索引工具

```bash
cd exercises

# 查看所有题目
python index.py list

# 搜索特定题目
python index.py attention
python index.py rope
```

## 📝 练习流程示例

以 `01_relu.py` 为例：

1. **阅读题目描述**（文件开头的注释）
2. **理解函数签名和要求**
3. **实现函数**：

```python
def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.maximum(x, torch.zeros_like(x))
```

4. **运行测试**：

```bash
python 01_relu.py
```

5. **查看输出**，确认实现正确

## 🎓 学习路径建议

### Week 1: 基础操作（2-3小时）
```bash
01_relu.py
02_softmax.py
16_cross_entropy.py
17_dropout.py
18_embedding.py
19_gelu.py
03_linear.py
04_layernorm.py
07_batchnorm.py
08_rmsnorm.py
```

### Week 2: 注意力机制（3-4小时）
```bash
05_attention.py              # 核心！先掌握这个
06_multihead_attention.py    # 多头注意力
09_causal_attention.py       # 因果注意力（GPT风格）
23_cross_attention.py        # 交叉注意力
10_gqa.py                    # 分组查询注意力
14_kv_cache.py              # KV缓存
24_rope.py                   # 旋转位置编码
```

### Week 3: 架构与训练（3-4小时）
```bash
13_gpt2_block.py            # GPT-2 Block（综合题）
15_mlp.py                   # SwiGLU MLP
26_lora.py                  # LoRA适配
28_moe.py                   # Mixture of Experts
29_adam.py                  # Adam优化器
30_cosine_lr.py             # 余弦学习率
21_gradient_clipping.py     # 梯度裁剪
31_gradient_accumulation.py # 梯度累积
```

### Week 4: 推理与高级（3-4小时）
```bash
32_topk_sampling.py         # Top-k/Top-p采样
33_beam_search.py           # Beam Search
11_sliding_window.py        # 滑动窗口注意力
12_linear_attention.py      # 线性注意力
25_flash_attention.py       # Flash Attention
34_speculative_decoding.py  # 推测解码
35_bpe.py                   # BPE分词器
36_int8_quantization.py     # INT8量化
37_dpo_loss.py              # DPO Loss
38_grpo_loss.py             # GRPO Loss
39_ppo_loss.py              # PPO Loss
```

## 💡 调试技巧

### 1. 打印张量形状
```python
def my_function(x):
    print(f"Input shape: {x.shape}")
    result = ...
    print(f"Output shape: {result.shape}")
    return result
```

### 2. 检查数值稳定性
```python
print(f"Has NaN: {torch.isnan(output).any()}")
print(f"Has Inf: {torch.isinf(output).any()}")
print(f"Min: {output.min()}, Max: {output.max()}")
```

### 3. 验证梯度
```python
x = torch.randn(2, 3, requires_grad=True)
y = my_function(x)
loss = y.sum()
loss.backward()
print(f"Gradient shape: {x.grad.shape}")
print(f"Gradient exists: {x.grad is not None}")
```

## 🔍 常见问题

### Q: 如何使用自动评测？
A: 这些 Python 文件不包含自动评测。如需评测，请使用原项目的 Jupyter notebook 环境。

### Q: 可以使用 PyTorch 内置函数吗？
A: 查看每个题目的 "Rules" 部分，会明确说明哪些函数可以用，哪些不能用。

### Q: 测试代码报错怎么办？
A: 这是正常的！在你实现函数之前，测试代码会报错。实现函数后再运行。

### Q: 如何查看参考答案？
A: 参考答案在原项目的 `solutions/` 目录中，文件名格式为 `XX_name_solution.ipynb`。

## 🚀 进阶练习

完成基础实现后，可以尝试：

1. **优化性能**：使用更高效的 PyTorch 操作
2. **添加测试**：编写更多边界情况测试
3. **实现变体**：例如实现不同的注意力机制变体
4. **组合使用**：将多个组件组合成完整模型

## 📚 推荐资源

- [PyTorch 官方文档](https://pytorch.org/docs/)
- [Attention Is All You Need 论文](https://arxiv.org/abs/1706.03762)
- [The Illustrated Transformer](http://jalammar.github.io/illustrated-transformer/)
- [d2l.ai - 动手学深度学习](https://d2l.ai/)

---

祝你练习愉快！记住：理解原理比记住代码更重要。🔥

# TorchCode 练习文件

这个目录包含了从 Jupyter notebook 中提取的 39 个 PyTorch 练习题目，每个题目都是一个独立的 Python 文件。

## 📁 文件结构

每个文件都包含：
- 题目描述（作为注释）
- 必要的 import 语句
- 待实现的函数模板
- 测试代码（可选运行）

## 🚀 使用方法

### 1. 直接编辑和运行

```bash
# 打开任意题目文件
vim 01_relu.py  # 或使用你喜欢的编辑器

# 实现函数后，直接运行测试
python 01_relu.py
```

### 2. 在 IDE 中练习

推荐使用 VSCode、PyCharm 等 IDE：
- 打开 `exercises` 目录
- 选择一个题目文件
- 实现函数
- 运行文件查看测试结果

### 3. 使用自动评测（可选）

如果你想使用原项目的自动评测系统，可以：

```python
# 在文件末尾添加：
from torch_judge import check
check("relu")  # 替换为对应的题目名称
```

然后在 Docker 环境中运行（需要先启动 TorchCode 项目）。

## 📋 题目列表

### 🧱 基础题目（Easy）
- `01_relu.py` - ReLU 激活函数
- `02_softmax.py` - Softmax 函数
- `16_cross_entropy.py` - 交叉熵损失
- `17_dropout.py` - Dropout 层
- `18_embedding.py` - Embedding 层
- `19_gelu.py` - GELU 激活函数
- `20_weight_init.py` - Kaiming 初始化
- `21_gradient_clipping.py` - 梯度裁剪
- `31_gradient_accumulation.py` - 梯度累积

### 🧠 中等难度（Medium）
- `03_linear.py` - 线性层
- `04_layernorm.py` - Layer Normalization
- `07_batchnorm.py` - Batch Normalization
- `08_rmsnorm.py` - RMS Normalization
- `15_mlp.py` - SwiGLU MLP
- `22_conv2d.py` - 2D 卷积
- `23_cross_attention.py` - 交叉注意力
- `26_lora.py` - LoRA 适配
- `27_vit_patch.py` - ViT Patch Embedding
- `29_adam.py` - Adam 优化器
- `30_cosine_lr.py` - 余弦学习率调度
- `32_topk_sampling.py` - Top-k/Top-p 采样
- `33_beam_search.py` - Beam Search

### 🔴 困难题目（Hard）
- `05_attention.py` - Scaled Dot-Product Attention
- `06_multihead_attention.py` - 多头注意力
- `09_causal_attention.py` - 因果自注意力
- `10_gqa.py` - 分组查询注意力
- `11_sliding_window.py` - 滑动窗口注意力
- `12_linear_attention.py` - 线性注意力
- `13_gpt2_block.py` - GPT-2 Block
- `14_kv_cache.py` - KV Cache Attention
- `24_rope.py` - RoPE 位置编码
- `25_flash_attention.py` - Flash Attention
- `28_moe.py` - Mixture of Experts
- `34_speculative_decoding.py` - 推测解码
- `35_bpe.py` - BPE 分词器
- `36_int8_quantization.py` - INT8 量化
- `37_dpo_loss.py` - DPO Loss
- `38_grpo_loss.py` - GRPO Loss
- `39_ppo_loss.py` - PPO Loss

## 💡 学习建议

1. **按顺序练习**：建议从简单题目开始，逐步提升难度
2. **理解原理**：不要只是实现功能，要理解背后的数学原理
3. **测试驱动**：先运行测试代码，理解预期输出，再实现函数
4. **反复练习**：重要的题目可以多次实现，直到能够默写
5. **查看参考**：如果卡住了，可以查看 `solutions/` 目录中的参考实现

## 🔗 相关资源

- 原项目：[TorchCode](https://github.com/duoan/TorchCode)
- 在线体验：[Hugging Face Spaces](https://huggingface.co/spaces/duoan/TorchCode)
- PyTorch 文档：[pytorch.org](https://pytorch.org/docs/)

## 📝 注意事项

- 这些文件不包含自动评测功能，如需使用评测系统，请运行原项目的 Jupyter notebook
- 测试代码仅供参考，实际面试中可能需要处理更多边界情况
- 建议在实现前先阅读题目要求，特别注意禁止使用的函数

---

祝你练习愉快！🔥

# 🔥 PyTorch Interview Practice

A curated collection of **49 PyTorch coding problems** covering everything from basic operations to cutting-edge architectures. Perfect for ML/AI engineering interview preparation.

[![Python](https://img.shields.io/badge/Python_3.8+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)
![Problems](https://img.shields.io/badge/problems-49-orange?style=flat-square)

---

## 🎯 Why This Repo?

Top tech companies (Meta, Google DeepMind, OpenAI, Anthropic) expect ML engineers to implement core operations **from scratch**. This repo provides:

- ✅ **49 hand-picked problems** - Most frequently asked in ML interviews
- ✅ **Pure Python files** - No Jupyter notebooks, easy to practice anywhere
- ✅ **Modern architectures** - DiT, CLIP, Perceiver, Deformable Attention
- ✅ **Complete coverage** - From ReLU to Diffusion Transformers
- ✅ **Interview-focused** - Exactly what you'll be asked to implement

---

## 🚀 Quick Start

```bash
# Clone the repo
git clone https://github.com/yourusername/pytorch-interview-practice.git
cd pytorch-interview-practice

# Start practicing
cd exercises
python 01_relu.py

# Search for topics
python index.py attention
python index.py dit
```

---

## 📋 Problem Categories

### 🟢 Fundamentals (9 problems)
Basic operations you must know cold.

| # | Problem | Key Concepts |
|---|---------|--------------|
| 01 | ReLU | Activation functions |
| 02 | Softmax | Numerical stability |
| 16 | Cross-Entropy Loss | Log-softmax trick |
| 17 | Dropout | Train/eval mode |
| 18 | Embedding | Lookup tables |
| 19 | GELU | Gaussian error linear unit |
| 20 | Kaiming Init | Variance scaling |
| 21 | Gradient Clipping | Norm-based clipping |
| 31 | Gradient Accumulation | Micro-batching |

### 🟡 Core Components (16 problems)
Essential building blocks of modern architectures.

| # | Problem | Key Concepts |
|---|---------|--------------|
| 03 | Linear Layer | `y = xW^T + b` |
| 04 | LayerNorm | Normalization |
| 07 | BatchNorm | Batch statistics |
| 08 | RMSNorm | LLaMA-style norm |
| 15 | SwiGLU MLP | Gated FFN |
| 22 | Conv2d | Convolution |
| 23 | Cross-Attention | Encoder-decoder |
| 26 | LoRA | Parameter-efficient fine-tuning |
| 27 | ViT Patch Embedding | Vision Transformer |
| 29 | Adam Optimizer | Adaptive learning rate |
| 30 | Cosine LR Scheduler | Learning rate annealing |
| 32 | Top-k/Top-p Sampling | Nucleus sampling |
| 33 | Beam Search | Sequence generation |
| 42 | Timestep Embedding | Diffusion conditioning |
| 44 | Patch Merging | Swin Transformer |
| 49 | SwiGLU | LLaMA activation |

### 🔴 Advanced (24 problems)
Interview differentiators - master these to stand out.

#### Attention Mechanisms
| # | Problem | Key Concepts |
|---|---------|--------------|
| 05 | Scaled Dot-Product Attention | `softmax(QK^T/√d)V` |
| 06 | Multi-Head Attention | Parallel heads |
| 09 | Causal Self-Attention | Autoregressive masking |
| 10 | Grouped Query Attention | LLaMA 2 |
| 11 | Sliding Window Attention | Mistral |
| 12 | Linear Attention | O(n) complexity |
| 14 | KV Cache Attention | Inference optimization |
| 24 | RoPE | Rotary position embedding |
| 25 | Flash Attention | Memory-efficient |
| 43 | CLIP Cross-Attention | Vision-language |
| 48 | Deformable Attention | Embodied AI |

#### Modern Architectures
| # | Problem | Key Concepts |
|---|---------|--------------|
| 13 | GPT-2 Block | Pre-norm Transformer |
| 28 | Mixture of Experts | Mixtral-style routing |
| 40 | DiT Block | Diffusion Transformer |
| 41 | DDPM Schedule | Noise scheduling |
| 45 | Perceiver Resampler | Flamingo |
| 46 | RoPE 2D | 2D position encoding |
| 47 | Contrastive Loss | CLIP |

#### Advanced Topics
| # | Problem | Key Concepts |
|---|---------|--------------|
| 34 | Speculative Decoding | Inference acceleration |
| 35 | BPE Tokenizer | Subword tokenization |
| 36 | INT8 Quantization | Model compression |
| 37 | DPO Loss | Alignment training |
| 38 | GRPO Loss | RLAIF |
| 39 | PPO Loss | Reinforcement learning |

---

## 🔥 Interview Must-Know (Top 10)

If you only have time for 10 problems, do these:

1. **05_attention.py** - Scaled Dot-Product Attention 🔥🔥🔥
2. **06_multihead_attention.py** - Multi-Head Attention 🔥🔥🔥
3. **40_dit_block.py** - DiT Block (Stable Diffusion 3) 🔥🔥🔥
4. **47_contrastive_loss.py** - CLIP Contrastive Loss 🔥🔥🔥
5. **43_clip_cross_attention.py** - CLIP Cross-Attention 🔥🔥🔥
6. **13_gpt2_block.py** - GPT-2 Block 🔥🔥
7. **24_rope.py** - RoPE (LLaMA) 🔥🔥
8. **14_kv_cache.py** - KV Cache Attention 🔥🔥
9. **45_perceiver_resampler.py** - Perceiver Resampler 🔥🔥
10. **48_deformable_attention.py** - Deformable Attention 🔥🔥

---

## 📚 Study Plans

### 🎯 1-Week Crash Course (Interview in 1 week)

**Day 1-2: Attention Fundamentals**
```bash
05_attention.py
06_multihead_attention.py
04_layernorm.py
```

**Day 3-4: Architecture Essentials**
```bash
13_gpt2_block.py
24_rope.py
14_kv_cache.py
```

**Day 5-7: Modern Must-Knows**
```bash
40_dit_block.py          # DiT Block
47_contrastive_loss.py   # CLIP Loss
43_clip_cross_attention.py # CLIP Attention
```

### 📅 6-Week Complete Course

**Week 1: Fundamentals**
- All 🟢 Easy problems (01-02, 16-21, 31)

**Week 2: Attention Deep Dive**
- 05, 06, 09, 10, 14, 23, 24

**Week 3: Architectures**
- 13, 15, 26-28, 49

**Week 4: Training & Inference**
- 29-33, 34

**Week 5: Diffusion & Vision-Language** ⭐
- 40-43, 45, 47

**Week 6: Advanced Topics**
- 11-12, 25, 35-39, 44, 46, 48

---

## 🎓 By Interview Focus

### 🤖 LLM / NLP
**Must-know**: 05, 06, 09, 10, 13, 14, 24, 26, 49
**Recommended**: 11, 12, 25, 32, 33, 37-39

### 🖼️ Multimodal / Vision-Language
**Must-know**: 40, 43, 45, 47
**Recommended**: 05, 06, 27, 42, 44

### 🤖 Embodied AI / Robotics
**Must-know**: 48, 43
**Recommended**: 05, 06, 27, 44, 46

### 🎨 Diffusion Models
**Must-know**: 40, 41, 42
**Recommended**: 05, 06, 43, 47

---

## 📖 How to Use

### File Structure
```
exercises/
├── 01_relu.py              # Problem description + template
├── 02_softmax.py
├── ...
├── 49_swiglu.py
├── README.md               # Detailed guide
├── QUICKSTART.md           # Quick start guide
├── 题单对照表.md           # Problem checklist
├── 我的练习进度.md         # Progress tracker
├── 快速参考.md             # Quick reference
├── index.py                # Search tool
├── check_syntax.py         # Syntax checker
└── example_usage.py        # Usage examples
```

### Each Problem File Contains
1. **Problem description** - What to implement
2. **Mathematical formula** - The theory
3. **Function signature** - Expected interface
4. **Requirements** - Rules and constraints
5. **Test code** - Verify your implementation

### Example Workflow
```python
# 1. Read the problem
# File: 05_attention.py

# 2. Implement the function
def scaled_dot_product_attention(Q, K, V):
    d_k = Q.size(-1)
    scores = torch.bmm(Q, K.transpose(1, 2)) / (d_k ** 0.5)
    attn_weights = torch.softmax(scores, dim=-1)
    return torch.bmm(attn_weights, V)

# 3. Run tests
python 05_attention.py
```

---

## 🛠️ Tools

### Search Problems
```bash
python index.py list        # List all problems
python index.py attention   # Search by keyword
python index.py dit         # Find DiT Block
```

### Check Syntax
```bash
python check_syntax.py      # Verify all files
```

### Track Progress
Edit `我的练习进度.md` to check off completed problems.

---

## 💡 Tips for Success

### 1. Understand the Math First
Don't just memorize code. Understand the formulas and why they work.

### 2. Draw Tensor Shapes
Sketch out tensor dimensions at each step. Most bugs are shape mismatches.

### 3. Start Simple
Test with small examples first. Use `print(x.shape)` liberally.

### 4. Compare with PyTorch
After implementing, compare your output with PyTorch's built-in version.

### 5. Practice Writing from Memory
The goal is to implement these without looking at references.

---

## 🎯 Common Interview Questions

### Attention
- "Implement scaled dot-product attention from scratch"
- "What's the difference between self-attention and cross-attention?"
- "How does causal masking work in GPT?"
- "Explain KV cache and why it's important"

### Modern Architectures
- "Implement a DiT block with adaLN-Zero"
- "How does CLIP's contrastive loss work?"
- "What's the difference between LoRA and full fine-tuning?"
- "Implement RoPE position encoding"

### Optimization
- "How does Flash Attention reduce memory?"
- "Implement gradient accumulation"
- "What's the difference between LayerNorm and RMSNorm?"

---

## 📚 Resources

### Papers
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer
- [DiT: Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)
- [CLIP: Learning Transferable Visual Models](https://arxiv.org/abs/2103.00020)
- [Flamingo: a Visual Language Model](https://arxiv.org/abs/2204.14198)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)

### Documentation
- [PyTorch Official Docs](https://pytorch.org/docs/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)

---

## 🤝 Contributing

Found a bug or want to add a problem? PRs welcome!

1. Fork the repo
2. Create your feature branch
3. Add your problem following the existing format
4. Submit a PR

---

## 📄 License

MIT License - feel free to use for interview prep, teaching, or any other purpose.

---

## 🙏 Acknowledgments

Inspired by [TorchCode](https://github.com/duoan/TorchCode) and countless ML interview experiences.

---

## ⭐ Star History

If this repo helped you ace your interview, consider giving it a star! ⭐

---

**Good luck with your interviews!** 🚀

Remember: Understanding > Memorization. Focus on the "why" not just the "how".

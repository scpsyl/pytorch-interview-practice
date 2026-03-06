# Contributing to PyTorch Interview Practice

Thank you for your interest in contributing! This guide will help you add new problems or improve existing ones.

## 📋 Problem Format

Each problem file should follow this structure:

```python
#
# # 🔴 Hard: Problem Title
#
# Brief description of what to implement.
#
# ### Mathematical Formula (if applicable)
# $$formula$$
#
# ### Signature
# ```python
# def function_name(args) -> return_type:
#     ...
# ```
#
# ### Requirements
# - Requirement 1
# - Requirement 2
# - Key concepts
#
# ### Key Concepts (optional)
# - Concept 1
# - Concept 2

import torch
import torch.nn as nn

# ✏️ YOUR IMPLEMENTATION HERE

def function_name(args):
    pass  # Replace this

# 测试代码（可选）
# 🧪 Test your implementation
x = torch.randn(2, 3)
print("Output:", function_name(x))
```

## 🎯 Difficulty Levels

- 🟢 **Easy**: Basic operations, single concept
- 🟡 **Medium**: Multiple concepts, moderate complexity
- 🔴 **Hard**: Complex architectures, multiple components

## ✅ Checklist for New Problems

- [ ] Clear problem description
- [ ] Mathematical formula (if applicable)
- [ ] Function signature with type hints
- [ ] List of requirements and constraints
- [ ] Test code with example usage
- [ ] Proper difficulty label
- [ ] No solution code (template only)
- [ ] Syntax check passes (`python check_syntax.py`)

## 📝 Naming Convention

Files should be named: `XX_descriptive_name.py`

Examples:
- `50_new_attention.py`
- `51_custom_loss.py`

## 🔍 What Makes a Good Problem?

1. **Interview-relevant**: Actually asked in ML interviews
2. **Self-contained**: Can be implemented in 20-50 lines
3. **Educational**: Teaches a key concept
4. **Testable**: Easy to verify correctness
5. **Clear requirements**: No ambiguity about what to implement

## 🚫 What to Avoid

- Problems requiring external datasets
- Problems with ambiguous requirements
- Overly simple problems (e.g., `x + y`)
- Problems requiring more than 100 lines of code
- Problems with multiple valid approaches without clear guidance

## 📚 Adding Documentation

If adding a new category of problems, update:
1. Main `README.md` - Add to problem categories
2. `exercises/README.md` - Add to detailed list
3. `exercises/index.py` - Add search keywords
4. `exercises/题单对照表.md` - Add to checklist

## 🧪 Testing

Before submitting:

```bash
# Check syntax
cd exercises
python check_syntax.py

# Test your problem file
python XX_your_problem.py
```

## 📤 Submitting

1. Fork the repository
2. Create a feature branch: `git checkout -b add-problem-name`
3. Add your problem file
4. Update documentation
5. Commit: `git commit -m "Add: Problem Name"`
6. Push: `git push origin add-problem-name`
7. Create a Pull Request

## 💡 Problem Ideas

Looking for ideas? Consider these topics:

### Attention Variants
- Sparse Attention
- Longformer Attention
- BigBird Attention

### Modern Architectures
- Mamba Block
- RWKV Attention
- Hyena Operator

### Vision
- Depth-wise Separable Conv
- Squeeze-and-Excitation
- Coordinate Attention

### Training
- Mixed Precision Training
- Gradient Checkpointing
- Label Smoothing

### Inference
- Continuous Batching
- PagedAttention
- Prefix Caching

## 🤝 Code of Conduct

- Be respectful and constructive
- Focus on educational value
- Keep problems interview-focused
- Maintain consistent formatting

## 📧 Questions?

Open an issue or start a discussion!

---

Thank you for contributing! 🙏

#!/usr/bin/env python3
"""
TorchCode 练习题目索引
快速查找和打开题目文件
"""

import os
import sys
from pathlib import Path


EXERCISES = {
    # 基础题目
    "relu": "01_relu.py",
    "softmax": "02_softmax.py",
    "cross_entropy": "16_cross_entropy.py",
    "dropout": "17_dropout.py",
    "embedding": "18_embedding.py",
    "gelu": "19_gelu.py",
    "kaiming": "20_weight_init.py",
    "grad_clip": "21_gradient_clipping.py",
    "grad_accum": "31_gradient_accumulation.py",

    # 中等难度
    "linear": "03_linear.py",
    "layernorm": "04_layernorm.py",
    "batchnorm": "07_batchnorm.py",
    "rmsnorm": "08_rmsnorm.py",
    "mlp": "15_mlp.py",
    "swiglu": "15_mlp.py",
    "conv2d": "22_conv2d.py",
    "cross_attn": "23_cross_attention.py",
    "lora": "26_lora.py",
    "vit": "27_vit_patch.py",
    "adam": "29_adam.py",
    "cosine_lr": "30_cosine_lr.py",
    "topk": "32_topk_sampling.py",
    "beam": "33_beam_search.py",

    # 困难题目
    "attention": "05_attention.py",
    "sdpa": "05_attention.py",
    "mha": "06_multihead_attention.py",
    "multihead": "06_multihead_attention.py",
    "causal": "09_causal_attention.py",
    "gqa": "10_gqa.py",
    "sliding": "11_sliding_window.py",
    "linear_attn": "12_linear_attention.py",
    "gpt2": "13_gpt2_block.py",
    "kv_cache": "14_kv_cache.py",
    "rope": "24_rope.py",
    "flash": "25_flash_attention.py",
    "moe": "28_moe.py",
    "speculative": "34_speculative_decoding.py",
    "bpe": "35_bpe.py",
    "int8": "36_int8_quantization.py",
    "quantization": "36_int8_quantization.py",
    "dpo": "37_dpo_loss.py",
    "grpo": "38_grpo_loss.py",
    "ppo": "39_ppo_loss.py",

    # 新增题目 - Diffusion Models
    "dit": "40_dit_block.py",
    "dit_block": "40_dit_block.py",
    "ddpm": "41_ddpm_schedule.py",
    "diffusion": "41_ddpm_schedule.py",
    "timestep": "42_timestep_embedding.py",
    "timestep_emb": "42_timestep_embedding.py",

    # 新增题目 - Vision-Language
    "clip_attn": "43_clip_cross_attention.py",
    "clip_cross": "43_clip_cross_attention.py",
    "perceiver": "45_perceiver_resampler.py",
    "resampler": "45_perceiver_resampler.py",
    "contrastive": "47_contrastive_loss.py",
    "clip_loss": "47_contrastive_loss.py",

    # 新增题目 - Advanced Vision
    "patch_merge": "44_patch_merging.py",
    "swin": "44_patch_merging.py",
    "rope_2d": "46_rope_2d.py",
    "rope2d": "46_rope_2d.py",
    "deformable": "48_deformable_attention.py",
    "deformable_attn": "48_deformable_attention.py",
    "swiglu": "49_swiglu.py",
}


def list_all():
    """列出所有题目"""
    print("TorchCode 练习题目列表\n")

    categories = {
        "[Easy] 基础题目": [
            "01_relu.py", "02_softmax.py", "16_cross_entropy.py",
            "17_dropout.py", "18_embedding.py", "19_gelu.py",
            "20_weight_init.py", "21_gradient_clipping.py",
            "31_gradient_accumulation.py"
        ],
        "[Medium] 中等难度": [
            "03_linear.py", "04_layernorm.py", "07_batchnorm.py",
            "08_rmsnorm.py", "15_mlp.py", "22_conv2d.py",
            "23_cross_attention.py", "26_lora.py", "27_vit_patch.py",
            "29_adam.py", "30_cosine_lr.py", "32_topk_sampling.py",
            "33_beam_search.py", "42_timestep_embedding.py",
            "44_patch_merging.py", "49_swiglu.py"
        ],
        "[Hard] 困难题目": [
            "05_attention.py", "06_multihead_attention.py",
            "09_causal_attention.py", "10_gqa.py", "11_sliding_window.py",
            "12_linear_attention.py", "13_gpt2_block.py", "14_kv_cache.py",
            "24_rope.py", "25_flash_attention.py", "28_moe.py",
            "34_speculative_decoding.py", "35_bpe.py",
            "36_int8_quantization.py", "37_dpo_loss.py",
            "38_grpo_loss.py", "39_ppo_loss.py"
        ],
        "[New] 新增题目 - Diffusion & Vision-Language": [
            "40_dit_block.py", "41_ddpm_schedule.py",
            "43_clip_cross_attention.py", "45_perceiver_resampler.py",
            "46_rope_2d.py", "47_contrastive_loss.py",
            "48_deformable_attention.py"
        ]
    }

    for category, files in categories.items():
        print(f"\n{category}")
        print("-" * 50)
        for f in files:
            num = f.split("_")[0]
            name = f.replace(".py", "").replace(f"{num}_", "")
            print(f"  {num}. {name}")


def search(keyword):
    """搜索题目"""
    keyword = keyword.lower()
    if keyword in EXERCISES:
        return EXERCISES[keyword]

    # 模糊搜索
    matches = []
    for key, file in EXERCISES.items():
        if keyword in key or keyword in file:
            matches.append((key, file))

    if len(matches) == 1:
        return matches[0][1]
    elif len(matches) > 1:
        print(f"找到 {len(matches)} 个匹配的题目：")
        for key, file in matches:
            print(f"  - {key}: {file}")
        return None
    else:
        print(f"未找到匹配的题目：{keyword}")
        return None


def main():
    if len(sys.argv) < 2:
        list_all()
        print("\n使用方法：")
        print("  python index.py list          # 列出所有题目")
        print("  python index.py <keyword>     # 搜索题目")
        print("\n示例：")
        print("  python index.py attention")
        print("  python index.py rope")
        return

    cmd = sys.argv[1].lower()

    if cmd == "list":
        list_all()
    else:
        file = search(cmd)
        if file:
            filepath = Path(__file__).parent / file
            print(f"\n找到题目：{file}")
            print(f"路径：{filepath}")
            print(f"\n运行命令：python {file}")


if __name__ == "__main__":
    main()

# Ascend NPU 支持与 MindSpeed 算子优化指引 (SCA-MLA)

各位工程师专家们，感谢您的支持！

本目录包含了我们结合 **SCA (Sparse Chunk Attention)** 和 **MLA (Multi-Head Latent Attention)** 的大语言模型核心 Attention 机制在华为昇腾 NPU 上的实现。

**核心诉求**是：希望专家协助分析我们的核心模型代码，评估其对 **MindSpeed核心算子** 的调用逻辑和优化支持是否合理，并指导是否存在进一步使用算子加速的空间。
```
torchrun --nproc_per_node=16 train_sca_mla.py \
    --phase 1 \
    --config config.json \
    --load_ckpt /mnt/turbo/mjx/model/qwen3/0.6B/model.safetensors \
    --data_path /mnt/turbo/mjx/data/fineweb/sample/10BT \
    --tokenizer_path /mnt/turbo/mjx/model/qwen3/0.6B \
    --seq_len 4096 \
    --batch_size 2
```
## 0506更新：接入 NPU 融合 Attention 算子

在 `model_sca_mla.py`中接入了 **`torch_npu.npu_fusion_attention`**（NPU 融合 Attention 算子），主要带来了以下提升：
- **算子替换**：替换了原有的标准 PyTorch Attention 拼接实现，直接调用底层的高效融合算子。
- **减少显存重排开销**：利用该算子原生支持的 `input_layout` 参数（如 BNSD），大量减少了张量维度的 `transpose` 和 `contiguous` 显存重排开销。
- **原生 Causal Mask 加速**：结合 `sparse_mode` 参数（目前针对 Prefill 配置为 `sparse_mode=3`）直接在算子内部实现高效的下三角掩码（Causal Mask），避免了额外 Mask 张量的显存分配，提升了算子的计算吞吐量。
PREFILL Latency 为78.740 ms 
DECODE Latency 为 59.129 ms

## 评审核心文件指南

为了方便您快速切入代码，我们将实现进行了拆分与注释梳理：

1. **`model_sca_mla_analysis.py` **
   - **说明**：我们在该文件内对代码注释进行了全面的梳理与扩充，增加了结构化的代码模块边界，并详细标注了：
     - NPU 张量处理瓶颈点（如 `transpose`, `contiguous`, `view`）。
     - SCA 机制中 `BlockIndexer` 的稀疏索引计算逻辑。
     - MLA 机制中 RoPE 旋转位置编码和低秩（Low-Rank）投影的流程。
   - **建议**：您可以直接从该文件入手，我们在注释中抛出了部分对 MindSpeed 算子融合的疑问与设想。

2. **`model_sca_mla.py`**
   - **说明**：最基础的标准模型骨架，包含基线的标准 PyTorch-NPU 算子调用以及最新接入的融合算子实现。

## 目录结构说明


*   `config.json`: 模型全局超参数配置文件（定义了 `n_layers`, `dim`, `kv_lora_rank`, Block 大小等）。

*   `benchmark_latency_sca.py`**: 延迟测试脚本，可以单独打印出 `SCA Indexer`、`MLA` 以及 `FFN` 网络在单层中的耗时占比。
*   `build_models.py`**: 用于在显存内快速动态构建 1B, 4B, 8B, 14B 等不同规模的模型以验证算子扩展性。

---
再次感谢各位专家的宝贵时间与专业建议！

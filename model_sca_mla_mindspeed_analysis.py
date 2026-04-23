"""
针对 MindSpeed/Ascend 优化的分析版本 (For Professional MindSpeed Engineers)

此文件基于原始的 model_sca_mla.py，从易读性和性能剖析的角度进行了重新梳理。
代码中标注了 [MindSpeed Optimization Point] (MindSpeed 优化点)，
指出了原生 PyTorch 操作在昇腾(Ascend)芯片上由于碎片化 Kernel 启动和访存开销造成的瓶颈，
"""

import math
from dataclasses import dataclass
from typing import Tuple, Optional, Literal

import torch
import torch_npu
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

try:
    from kernel import act_quant, fp8_gemm, fp8_index
    HAS_KERNEL = True
except Exception:
    HAS_KERNEL = False

world_size = 1
rank = 0
block_size = 128

@dataclass
class ModelArgs:
    """
    模型超参数配置
    包含了对长文本(YaRN/RoPE)、多头潜在注意力(MLA)以及稀疏上下文注意力(SCA)的所有配置项。
    """
    max_batch_size: int = 8
    max_seq_len: int = 4096 * 4
    dtype: Literal["bf16", "fp8"] = "bf16"
    scale_fmt: Optional[str] = None
    vocab_size: int = 102400
    dim: int = 1536
    inter_dim: int = 10944
    n_layers: int = 12
    n_dense_layers: int = 12     # Dense 层数
    n_heads: int = 12
    
    # ---------------- MLA 相关维度配置 ----------------
    q_lora_rank: int = 448       # Query 的低秩维度
    kv_lora_rank: int = 512      # KV 的低秩维度
    qk_nope_head_dim: int = 128  # 不带位置编码的 QK 投影维度
    qk_rope_head_dim: int = 64   # 带旋转位置编码的 QK 投影维度
    v_head_dim: int = 128        # Value 的投影维度
    
    # ---------- RoPE / YaRN 长文本外推配置 ----------
    original_seq_len: int = 4096
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 1.
    
    # ---------------- 优化与特性开关 ----------------
    use_custom_kernel: bool = False
    use_value_gate: bool = True  # SCA (Sparse Context Attention) 的价值感知门控
    use_kv_offload: bool = False # 是否将 KV Cache 退卸到 CPU 内存

    @classmethod
    def from_json(cls, path: str):
        import json
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return cls(**config)

# =========================================================================
# 分布式与线性代数模块 (Distributed & Linear Modules)
# =========================================================================

class ParallelEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        assert vocab_size % world_size == 0
        self.part_vocab_size = (vocab_size // world_size)
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [MindSpeed Optimization Point 1: 分布式 Embedding]
        当前使用基础的手动 mask 和 dist.all_reduce。
        在极致优化下，可替换为 mindspeed.core.tensor_parallel.VocabParallelEmbedding，
        该实现对通信和前反向重叠(Overlap)有更好的支持。
        """
        if world_size > 1:
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
            x = x - self.vocab_start_idx
            x[mask] = 0
        y = F.embedding(x, self.weight)
        if world_size > 1:
            y[mask] = 0
            dist.all_reduce(y)
        return y


def weight_dequant(weight, scale):
    # FP8 的反量化逻辑模拟
    shape = weight.shape
    assert weight.dim() == 2
    weight = weight.view(shape[0] // block_size, block_size, shape[1] // block_size, block_size).transpose(1, 2).contiguous().view(-1, block_size * block_size)
    weight = (weight.float() * scale.view(-1, 1).float()).to(torch.get_default_dtype()).view(shape[0] // block_size, shape[1] // block_size, block_size, block_size).transpose(1, 2).contiguous().view(shape)
    return weight

def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None,
           scale_fmt: Optional[str] = None, use_custom_kernel: bool = HAS_KERNEL) -> torch.Tensor:
    assert bias is None
    if weight.dtype != torch.float8_e4m3fn:
        return F.linear(x, weight)
    else:
        if use_custom_kernel:
            x, scale = act_quant(x, block_size, scale_fmt)
            return fp8_gemm(x, scale, weight, weight.scale)
        else:
            w_dq = weight_dequant(weight, weight.scale)
            return F.linear(x, w_dq)

class Linear(nn.Module):
    dtype = torch.bfloat16
    scale_fmt: Optional[str] = None
    use_custom_kernel: bool = HAS_KERNEL

    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype or Linear.dtype))
        if self.weight.element_size() == 1:
            scale_out_features = (out_features + block_size - 1) // block_size
            scale_in_features = (in_features + block_size - 1) // block_size
            self.weight.scale = self.scale = nn.Parameter(torch.empty(scale_out_features, scale_in_features, dtype=torch.float32))
        else:
            self.register_parameter("scale", None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(x, self.weight, self.bias, self.scale_fmt, self.use_custom_kernel)

class ColumnParallelLinear(Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert out_features % world_size == 0
        self.part_out_features = out_features // world_size
        super().__init__(in_features, self.part_out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [MindSpeed Optimization Point 2: Column Parallel]
        在这里，可以通过 MindSpeed Megatron-Core 引入 Sequence Parallelism (SP)。
        配合 SP 时，输入 x 可以通过 f-gather-matmul 操作与矩阵乘融合同步执行。
        """
        y = linear(x, self.weight, self.bias, self.scale_fmt, self.use_custom_kernel)
        return y

class RowParallelLinear(Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = False, reduce_output = True, dtype = None):
        assert in_features % world_size == 0
        self.part_in_features = in_features // world_size
        self.reduce_output = reduce_output
        super().__init__(self.part_in_features, out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [MindSpeed Optimization Point 3: Row Parallel 的 Reduce]
        当前的 all_reduce 是阻塞式的。
        在使用 Sequence Parallelism (SP) 时，可转为 ReduceScatter-MatMul 融合算子，
        进一步隐藏通信成本。可参考 mindspeed.core.tensor_parallel.RowParallelLinear。
        """
        y = linear(x, self.weight, None, self.scale_fmt, self.use_custom_kernel)
        if self.reduce_output and world_size > 1:
            y = y.float()
            dist.all_reduce(y)
        if self.bias is not None:
            y += self.bias
        return y.type_as(x)


# =========================================================================
# 基础算子模块 (Operators: Norm, RoPE, MLP)
# =========================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None):
        """
        [MindSpeed Optimization Point 4: RMSNorm 与残差融合]
        原生 Python 代码拆分了平方、求均值、相加、求逆平方根、点乘等 5-6 个运算，这对 NPU 的访存极不友好。
        优化建议：
        直接使用 `torch_npu.npu_rms_norm` 或 `mindspeed.ops.rms_norm`。
        并且很多高性能库提供带 Residual 的融合 Norm 算子（FusedRMSNormWithAdd）。
        """
        dtype = x.dtype
        if residual is None:
            x = x.float()
            var = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(var + self.eps)
            return (self.weight * x).to(dtype)
        else:
            x = residual = x.float() + residual.float()
            var = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(var + self.eps)
            return (self.weight * x).to(dtype), residual.to(dtype)

# ----- 位置编码 (RoPE) -----
def precompute_freqs_cis(args: ModelArgs) -> torch.Tensor:
    # ... 省略部分生成频率表内容，此部分在初始化时完成，性能不敏感 ...
    dim = args.qk_rope_head_dim
    seqlen = args.max_seq_len
    beta_fast, beta_slow = args.beta_fast, args.beta_slow
    base, factor = args.rope_theta, args.rope_factor

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim-1)

    def linear_ramp_factor(min, max, dim):
        if min == max: max += 0.001
        return torch.clamp((torch.arange(dim, dtype=torch.float32) - min) / (max - min), 0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if seqlen > args.original_seq_len:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, args.original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)

def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, interleaved: bool = True) -> torch.Tensor:
    """
    [MindSpeed Optimization Point 5: Rotary Position Embedding]
    现在的写法大量使用了 view, view_as_complex, polar 以及实数与复数交互，且有拆片 (cat) 动作。
    在 NPU 上，这一坨操作会导致反复 Launch Kernel 和非连续内存读取。
    优化建议：
    全部替换为融合的 `mindspeed.ops.npu_rotary_position_embedding` 或类似的高效 RoPE 算子。
    将 (cos, sin) 直接丢给底层 C++ Kernel 计算。
    """
    dtype = x.dtype
    shape = x.shape
    if not interleaved:
        x = x.view(*shape[:-1], 2, -1).transpose(-1, -2).contiguous()
    x = torch.view_as_complex(x.float().view(*shape[:-1], -1, 2))
    freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    y = torch.view_as_real(x * freqs_cis).flatten(3)
    if not interleaved:
        y = torch.cat([y[..., 0::2], y[..., 1::2]], dim=-1)
    return y.to(dtype)


class MLP(nn.Module):
    def __init__(self, dim: int, inter_dim: int, reduce_output: bool = True):
        super().__init__()
        self.w1 = ColumnParallelLinear(dim, inter_dim)
        self.w2 = RowParallelLinear(inter_dim, dim, reduce_output=reduce_output)
        self.w3 = ColumnParallelLinear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [MindSpeed Optimization Point 6: SwiGLU 激活函数融合]
        当前写法: F.silu(w1_out) * w3_out
        这种写法会产生3个步骤：跑w1，算silu，再和w3逐元素乘，显存开销极大。
        优化建议：
        直接替换为 mindspeed.ops.swiglu(w1(x), w3(x))。它能让两张大矩阵并行计算后，在 Kernel 内完成激活相乘不落盘。
        """
        return self.w2((F.silu(self.w1(x).float()) * self.w3(x).float()).type_as(x))


# =========================================================================
# SCA (Sparse Context Attention) 与 MLA (Multi-Head Latent Attention) 模块
# =========================================================================

class BlockIndexer(torch.nn.Module):
    """
    SCA 机制的核心：动态块索引器。
    用于在超长上下文中（例如 10 万 token），评估哪些 Block 里的 KV 存在信息价值，从而实现 O(1) 复杂度的 Attention。
    """
    def __init__(self, args: ModelArgs, chunk_size=64, init_blocks=1, local_blocks=1, topk_blocks=4):
        super().__init__()
        self.chunk_size = chunk_size
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.topk_blocks = topk_blocks
        self.kv_lora_rank = args.kv_lora_rank
        summary_dim = self.kv_lora_rank * 3
        
        self.wq_summary = Linear(args.dim, summary_dim)
        self.use_value_gate = getattr(args, 'use_value_gate', True)
        if self.use_value_gate:
            self.value_gate = torch.nn.Sequential(
                Linear(summary_dim, args.dim // 4),
                torch.nn.SiLU(), 
                Linear(args.dim // 4, 1),
                torch.nn.Sigmoid()
            )
        else:
            self.register_parameter("value_gate", None)
        max_blocks = args.max_seq_len // chunk_size + 1
        self.register_buffer("block_summary_cache", torch.zeros(args.max_batch_size, max_blocks, summary_dim), persistent=False)

    def update_summary(self, bsz, start_pos, seqlen, kv_latent):
        num_blocks = seqlen // self.chunk_size
        if num_blocks == 0: return
        kv_reshaped = kv_latent[:, :num_blocks * self.chunk_size].view(bsz, num_blocks, self.chunk_size, self.kv_lora_rank)
        
        # [MindSpeed Optimization Point 7] 
        # 这里的大规模 max/min/mean 在长序列降维时会稍微有些多余的算子流，
        # 如果能在 NPU 上做自定义 Reduction 算子（比如 fused_chunk_summary），会快很多。
        kv_max = kv_reshaped.float().max(dim=2).values
        kv_min = kv_reshaped.float().min(dim=2).values
        kv_mean = kv_reshaped.float().mean(dim=2)
        
        kv_summary = torch.cat([kv_max, kv_min, kv_mean], dim=-1).to(kv_latent.dtype)
        start_block = start_pos // self.chunk_size
        end_block = start_block + num_blocks
        self.block_summary_cache[:bsz, start_block:end_block] = kv_summary

    def forward(self, x, start_pos):
        bsz = x.size(0)
        current_block = start_pos // self.chunk_size
        q_summary = self.wq_summary(x)
        valid_summaries = self.block_summary_cache[:bsz, :current_block + 1].to(q_summary.dtype)
        
        # [MindSpeed Optimization Point 8]
        # 此处的矩阵打分 (einsum) 以及 Value Gate 门控是基于小矩阵的，一般耗时占比较低。
        # 如果追求极速，Value Gate 内部的 SiLU+Linear 可以用自定义小算子融掉。
        match_scores = torch.einsum("bnd,bmd->bnm", q_summary, valid_summaries).squeeze(1)
        if self.use_value_gate:
            v_gate = self.value_gate(valid_summaries).squeeze(-1)
            scores = match_scores * v_gate
        else:
            scores = match_scores
        
        mask = torch.zeros_like(scores, dtype=torch.bool)
        num_blocks = scores.shape[-1]
        
        if self.init_blocks > 0:
            mask[:, :min(self.init_blocks, num_blocks)] = True
            scores[:, :min(self.init_blocks, num_blocks)] = -float('inf')
        if self.local_blocks > 0:
            lb = max(0, current_block - self.local_blocks + 1)
            mask[:, lb:current_block + 1] = True
            scores[:, lb:current_block + 1] = -float('inf')
            
        k_to_select = min(self.topk_blocks, max(0, num_blocks - self.init_blocks - self.local_blocks))
        if k_to_select > 0:
            topk_idx = scores.topk(k_to_select, dim=-1)[1]
            mask.scatter_(1, topk_idx, True)

        return mask


class MLA(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.q_lora_rank = args.q_lora_rank
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        self.v_head_dim = args.v_head_dim

        self.wq_a = Linear(self.dim, self.q_lora_rank)
        self.q_norm = RMSNorm(self.q_lora_rank)
        self.wq_b = ColumnParallelLinear(self.q_lora_rank, self.n_heads * self.qk_head_dim)
        self.wkv_a = Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim)
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        self.wkv_b = ColumnParallelLinear(self.kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim))
        self.wo = RowParallelLinear(self.n_heads * self.v_head_dim, self.dim)
        self.softmax_scale = self.qk_head_dim ** -0.5
        self.scale_fmt = args.scale_fmt
        self.use_custom_kernel = args.use_custom_kernel
        
        if args.max_seq_len > args.original_seq_len:
            mscale = 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale

        self.indexer = BlockIndexer(args)
        self.use_kv_offload = getattr(args, "use_kv_offload", False)

        if self.use_kv_offload:
            self.kv_cache = torch.zeros(args.max_batch_size, args.max_seq_len, self.kv_lora_rank, device='cpu', pin_memory=True)
            self.pe_cache = torch.zeros(args.max_batch_size, args.max_seq_len, self.qk_rope_head_dim, device='cpu', pin_memory=True)
        else:
            self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.kv_lora_rank), persistent=False)
            self.register_buffer("pe_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.qk_rope_head_dim), persistent=False)

        self.dequant_wkv_b = None

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, is_prefill: bool):
        bsz, seqlen, _ = x.size()
        end_pos = start_pos + seqlen
        
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr)
        q = q.view(bsz, seqlen, self.n_local_heads, self.qk_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe = apply_rotary_emb(q_pe, freqs_cis)
        
        kv = self.wkv_a(x)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_norm(kv)
        k_pe = apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis)
        
        # 缓存操作
        if self.use_custom_kernel:
            kv_fp8, kv_scale = act_quant(kv, block_size, self.scale_fmt)
            kv_simulated = (kv_fp8.view(-1, block_size).float() * kv_scale.view(-1, 1)).to(kv.dtype).view_as(kv)
            if self.use_kv_offload:
                self.kv_cache[:bsz, start_pos:end_pos].copy_(kv_simulated, non_blocking=True)
            else:
                self.kv_cache[:bsz, start_pos:end_pos] = kv_simulated
        else:
            if self.use_kv_offload:
                self.kv_cache[:bsz, start_pos:end_pos].copy_(kv, non_blocking=True)
            else:
                self.kv_cache[:bsz, start_pos:end_pos] = kv
            
        if is_prefill:
            self.indexer.update_summary(bsz, start_pos, seqlen, kv)
            
        if self.use_kv_offload:
            self.pe_cache[:bsz, start_pos:end_pos].copy_(k_pe.squeeze(2), non_blocking=True)
        else:
            self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2)
        
        # ----------- Attention 计算阶段 -----------
        if is_prefill:    
            # --- 阶段一：MHA Prefill (全上下文) ---
            q = torch.cat([q_nope, q_pe], dim=-1)
            kv = self.wkv_b(kv)
            kv = kv.view(bsz, seqlen, self.n_local_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            k = torch.cat([k_nope, k_pe.expand(-1, -1, self.n_local_heads, -1)], dim=-1)
            
            try:
                """
                [MindSpeed Optimization Point 9: NPU FlashAttention (Prefill)]
                原生 PyTorch 的 SDPA 在 NPU 上不一定能调用到最极致底层的 Fused Kernel。
                建议确保此处的 `flash_attn_func` 可以成功 hook 到 `mindspeed.ops.npu_flash_attention` 
                或者直接使用 Ascend NPU 级别的专属 Flash Attention API，对于填充阶段来说提升巨大。
                """
                from flash_attn import flash_attn_func
                v_padded = torch.nn.functional.pad(v, (0, q.shape[-1] - v.shape[-1]))
                x = flash_attn_func(q, k, v_padded, causal=True, softmax_scale=self.softmax_scale)
                x = x[..., :v.shape[-1]]
            except ImportError:
                import torch.nn.functional as F
                x = F.scaled_dot_product_attention(
                    q.transpose(1,2), k.transpose(1,2), v.transpose(1,2), 
                    is_causal=True, scale=self.softmax_scale).transpose(1,2)
                    
        else:                   
            # --- 阶段二：MQA Decode (O(1) 稀疏解码) ---
            if self.dequant_wkv_b is None and self.wkv_b.scale is not None:
                self.dequant_wkv_b = weight_dequant(self.wkv_b.weight, self.wkv_b.scale)
            wkv_b = self.wkv_b.weight if self.dequant_wkv_b is None else self.dequant_wkv_b
            wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank)
            
            q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
            
            # 使用 Indexer 获取被选中的稀疏块
            block_mask = self.indexer(x, start_pos)
            chunk_size = self.indexer.chunk_size
            token_mask = torch.repeat_interleave(block_mask, chunk_size, dim=-1)[:, :end_pos]
            
            sparse_kv_cache = []
            sparse_pe_cache = []
            valid_seq_lens = []
            
            """
            [MindSpeed Optimization Point 10: 稀疏缓存抓取 (Gather) 的优化]
            此处循环为 Batch 内的不同样本分别抓取非连续切片。
            这不仅产生了大量的 CPU -> NPU 或者显存内搬运开销，
            如果能使用 NPU 专属的 Fused PagedAttention 或 Custom Sparse Gather 算子提取连续块，性能极佳。
            """
            for i in range(bsz):
                valid_idx = token_mask[i].nonzero(as_tuple=True)[0]
                if self.use_kv_offload:
                    max_allowed_blocks = self.kv_cache.shape[1] // chunk_size
                    valid_block_idx_cpu = block_mask[i].nonzero(as_tuple=True)[0].cpu()
                    valid_block_idx_cpu = valid_block_idx_cpu[valid_block_idx_cpu < max_allowed_blocks]
                    actual_num_blocks = max_allowed_blocks
                    
                    fetched_kv = self.kv_cache[i, :actual_num_blocks * chunk_size].view(actual_num_blocks, chunk_size, -1)[valid_block_idx_cpu]
                    fetched_pe = self.pe_cache[i, :actual_num_blocks * chunk_size].view(actual_num_blocks, chunk_size, -1)[valid_block_idx_cpu]
                    
                    fetched_kv = fetched_kv.to(x.device, non_blocking=True).view(-1, self.kv_lora_rank)
                    fetched_pe = fetched_pe.to(x.device, non_blocking=True).view(-1, self.qk_rope_head_dim)
                    
                    sparse_kv_cache.append(fetched_kv[:valid_idx.shape[0]])
                    sparse_pe_cache.append(fetched_pe[:valid_idx.shape[0]])
                else:
                    sparse_kv_cache.append(self.kv_cache[i, valid_idx])
                    sparse_pe_cache.append(self.pe_cache[i, valid_idx])
                valid_seq_lens.append(valid_idx.shape[0])
            
            min_seq_len = min(valid_seq_lens)
            if min_seq_len == 0:
                sparse_kv_cache = self.kv_cache[:bsz, :0]
                sparse_pe_cache = self.pe_cache[:bsz, :0]
            else:
                sparse_kv_cache = torch.stack([sq[:min_seq_len] for sq in sparse_kv_cache], dim=0)
                sparse_pe_cache = torch.stack([sp[:min_seq_len] for sp in sparse_pe_cache], dim=0)

            # --- O(1) 稀疏注意力打分计算 ---
            # [MindSpeed Optimization] Einsum 能够胜任小矩阵，若有专门为 MLA 解码定制的 decode 算子，替换此部分即可。
            scores = (torch.einsum("bshc,btc->bsht", q_nope, sparse_kv_cache) +
                      torch.einsum("bshr,btr->bsht", q_pe, sparse_pe_cache)) * self.softmax_scale

            scores = scores.softmax(dim=-1)
            x = torch.einsum("bsht,btc->bshc", scores, sparse_kv_cache)
            x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])
            
        x = self.wo(x.flatten(2))
        return x


class Block(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.attn = MLA(args)
        self.ffn = MLP(args.dim, args.inter_dim)
        self.attn_norm = RMSNorm(args.dim)
        self.ffn_norm = RMSNorm(args.dim)

    def forward(self, x: torch.Tensor, residual: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        # [MindSpeed/Ascend 备注]
        # 使用 NPU Norm 算子时，可以就地实现 residual 加法并返回更新后的 x 与 residual，
        # 此处的 Python 层分支 (if residual is None:) 在使用融合算子后可大大简化。
        if residual is None:
            x, residual = self.attn_norm(x), x
        else:
            x, residual = self.attn_norm(x, residual)
        x = self.attn(x, start_pos, freqs_cis, is_prefill)
        
        x, residual = self.ffn_norm(x, residual)
        x = self.ffn(x)
        return x, residual


class Transformer(nn.Module):
    def __init__(self, args: ModelArgs):
        global world_size, rank
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        Linear.dtype = torch.float8_e4m3fn if args.dtype == "fp8" else torch.bfloat16
        Linear.scale_fmt = args.scale_fmt
        super().__init__()
        self.max_seq_len = args.max_seq_len
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(Block(layer_id, args))
        self.norm = RMSNorm(args.dim)
        self.head = ColumnParallelLinear(args.dim, args.vocab_size, dtype=torch.float32)
        self.register_buffer("freqs_cis", precompute_freqs_cis(args), persistent=False)

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, start_pos: int = 0):
        seqlen = tokens.size(1)
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        is_prefill = seqlen > 1
        
        h, residual = self.embed(tokens), None
        for layer in self.layers:
            h, residual = layer(h, residual, start_pos, freqs_cis, is_prefill)
            
        h, _ = self.norm(h, residual)
        logits = self.head(h[:, -1].float())
        
        if world_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(world_size)]
            dist.all_gather(all_logits, logits)
            logits = torch.cat(all_logits, dim=-1)
        return logits


if __name__ == "__main__":
    import torch_npu
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("npu")
    torch.manual_seed(0)
    args = ModelArgs.from_json("config.json")
    x = torch.randint(0, args.vocab_size, (2, 128))
    model = Transformer(args)
    print(model(x).size())


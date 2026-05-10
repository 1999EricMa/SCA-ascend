import math
from dataclasses import dataclass
from typing import Tuple, Optional, Literal

import torch
import torch_npu
from torch import nn
import torch.nn.functional as F
import torch.distributed as dist

class TPIdentity(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_output):
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size > 1:
            grad_input = grad_output.clone()
            dist.all_reduce(grad_input)
            return grad_input
        return grad_output

class TPAllReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = x.clone()
        dist.all_reduce(y)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output

class TPAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size == 1: return x
        output = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(output, x)
        return torch.cat(output, dim=-1)

    @staticmethod
    def backward(ctx, grad_output):
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if world_size == 1: return grad_output
        rank = dist.get_rank() if dist.is_initialized() else 0
        chunk_size = grad_output.size(-1) // world_size
        # 使用 .clone() 避免视图绑定，使 2.5GB 的原始梯度张量能被立即垃圾回收
        return grad_output[..., rank*chunk_size : (rank+1)*chunk_size].clone()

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
    Data class for defining model arguments and hyperparameters.

    Attributes:
        max_batch_size (int): Maximum batch size.
        max_seq_len (int): Maximum sequence length.
        dtype (Literal["bf16", "fp8"]): Data type for computations.
        scale_fmt (Optional[str]): Format for quantization scale.
        vocab_size (int): Vocabulary size.
        dim (int): Model dimension.
        inter_dim (int): Intermediate dimension for MLP layers.
        n_layers (int): Number of transformer layers.
        n_dense_layers (int): Number of dense layers in the model.
        n_heads (int): Number of attention heads.
        q_lora_rank (int): LoRA rank for query projections.
        kv_lora_rank (int): LoRA rank for key-value projections.
        qk_nope_head_dim (int): Dimension for query-key projections without positional embeddings.
        qk_rope_head_dim (int): Dimension for query-key projections with rotary embeddings.
        v_head_dim (int): Dimension for value projections.
        original_seq_len (int): Original sequence length.
        rope_theta (float): Base for rotary positional encoding.
        rope_factor (float): Scaling factor for extended sequence lengths.
        beta_fast (int): Fast beta correction factor.
        beta_slow (int): Slow beta correction factor.
        mscale (float): Scaling factor for extended attention.
    """
    max_batch_size: int = 8
    max_seq_len: int = 4096 * 4
    dtype: Literal["bf16", "fp8"] = "bf16"
    scale_fmt: Optional[str] = None
    vocab_size: int = 102400
    dim: int = 1536
    inter_dim: int = 10944
    n_layers: int = 12
    n_dense_layers: int = 12
    n_heads: int = 12
    # mla
    q_lora_rank: int = 448
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    # yarn
    original_seq_len: int = 4096
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    mscale: float = 1.
    # optimization
    use_custom_kernel: bool = False
    # sca
    use_value_gate: bool = True  # Value-Aware 门控机制开关
    use_kv_offload: bool = False # 是否将KV Cache卸载到内存

    @classmethod
    def from_json(cls, path: str):
        import json
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)
        return cls(**config)

class ParallelEmbedding(nn.Module):
    """
    Embedding layer with parallelism support across distributed processes.

    Args:
        vocab_size (int): Vocabulary size.
        dim (int): Embedding dimension.
    """
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        assert vocab_size % world_size == 0, f"Vocabulary size must be divisible by world size (world_size={world_size})"
        self.part_vocab_size = (vocab_size // world_size)
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for parallel embedding layer.

        Args:
            x (torch.Tensor): Input tensor containing token indices.

        Returns:
            torch.Tensor: Embedded representations.

        Raises:
            ValueError: If `world_size` is not defined.
        """
        if world_size > 1:
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
            x = x - self.vocab_start_idx
            x[mask] = 0
        y = F.embedding(x, self.weight)
        if world_size > 1:
            y[mask] = 0
            y = TPAllReduce.apply(y)
        return y


def weight_dequant(weight, scale):
    shape = weight.shape
    assert weight.dim() == 2
    weight = weight.view(shape[0] // block_size, block_size, shape[1] // block_size, block_size).transpose(1, 2).contiguous().view(-1, block_size * block_size)
    weight = (weight.float() * scale.view(-1, 1).float()).to(torch.get_default_dtype()).view(shape[0] // block_size, shape[1] // block_size, block_size, block_size).transpose(1, 2).contiguous().view(shape)
    return weight

def linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None,
           scale_fmt: Optional[str] = None, use_custom_kernel: bool = HAS_KERNEL) -> torch.Tensor:
    """
    Applies a linear transformation to the incoming data: y = xA^T + b.
    This function supports specialized implementations based on quantization
    and tensor formats.

    Args:
        x (torch.Tensor): The input tensor.
        weight (torch.Tensor): The weight tensor. It may be quantized and
            requires dequantization for certain cases.
        bias (Optional[torch.Tensor]): The bias tensor to be added. Default is None.
        scale_fmt (Optional[str]): The format of scaling factors.

    Returns:
        torch.Tensor: The result of the linear transformation, which may involve
        quantization-aware computations depending on the input parameters.

    Notes:
        - If `weight` is quantized (e.g., `element_size() == 1`), a dequantized version
          is used for computation.
        - For other cases, the function applies quantization to `x` and uses `fp8_gemm` for computation.
    """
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
    """
    Custom linear layer with support for quantized weights and optional bias.

    Args:
        in_features (int): Number of input features.
        out_features (int): Number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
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
        """
        Forward pass for the custom linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor after linear computation.
        """
        return linear(x, self.weight, self.bias, self.scale_fmt, self.use_custom_kernel)


class ColumnParallelLinear(Linear):
    """
    Linear layer with column parallelism, splitting output features across distributed processes.

    Args:
        in_features (int): Number of input features.
        out_features (int): Total number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, dtype = None):
        assert out_features % world_size == 0, f"Output features must be divisible by world size (world_size={world_size})"
        self.part_out_features = out_features // world_size
        super().__init__(in_features, self.part_out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for column parallel linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor with column-parallel computation.
        """
        if world_size > 1:
            x = TPIdentity.apply(x)
        y = linear(x, self.weight, self.bias, self.scale_fmt, self.use_custom_kernel)
        return y


class RowParallelLinear(Linear):
    """
    Linear layer with row parallelism, splitting input features across distributed processes.

    Args:
        in_features (int): Total number of input features.
        out_features (int): Number of output features.
        bias (bool): Whether to include a bias term. Defaults to False.
        dtype (optional): Data type for the layer. Defaults to `torch.bfloat16`.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, reduce_output = True, dtype = None):
        assert in_features % world_size == 0, f"Input features must be divisible by world size (world_size={world_size})"
        self.part_in_features = in_features // world_size
        self.reduce_output = reduce_output
        super().__init__(self.part_in_features, out_features, bias, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for row parallel linear layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Transformed tensor with row-parallel computation.
        """
        y = linear(x, self.weight, None, self.scale_fmt, self.use_custom_kernel)
        if self.reduce_output and world_size > 1:
            y = TPAllReduce.apply(y.float())
        if self.bias is not None:
            y += self.bias
        return y.type_as(x)


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Args:
        dim (int): Dimension of the input tensor.
        eps (float): Epsilon value for numerical stability. Defaults to 1e-6.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, residual: Optional[torch.Tensor] = None):
        """
        Forward pass for RMSNorm.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Normalized tensor with the same shape as input.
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


def precompute_freqs_cis(args: ModelArgs) -> torch.Tensor:
    """
    Precomputes frequency-based complex exponential values for rotary positional embeddings.

    Args:
        args (ModelArgs): Model arguments containing positional embedding parameters.

    Returns:
        torch.Tensor: Precomputed complex exponential values for positional embeddings.
    """
    dim = args.qk_rope_head_dim
    seqlen = args.max_seq_len
    beta_fast = args.beta_fast
    beta_slow = args.beta_slow
    base = args.rope_theta
    factor = args.rope_factor

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        """
        Computes the correction dimension for a given number of rotations in the rotary positional embedding.

        Args:
            num_rotations (float): Number of rotations to compute the correction for.
            dim (int): Dimensionality of the embedding space.
            base (float): Base value for the exponential computation.
            max_seq_len (int): Maximum sequence length.

        Returns:
            float: The correction dimension based on the input parameters.
        """
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        """
        Computes the range of correction dimensions for rotary positional embeddings.

        Args:
            low_rot (float): Lower bound for the number of rotations.
            high_rot (float): Upper bound for the number of rotations.
            dim (int): Dimensionality of the embedding space.
            base (float): Base value for the exponential computation.
            max_seq_len (int): Maximum sequence length.

        Returns:
            Tuple[int, int]: The range of correction dimensions (low, high), clamped to valid indices.
        """
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim-1)

    def linear_ramp_factor(min, max, dim):
        """
        Computes a linear ramp function used to smooth values between a minimum and maximum range.

        Args:
            min (float): Minimum value for the ramp function.
            max (float): Maximum value for the ramp function.
            dim (int): Dimensionality of the ramp tensor.

        Returns:
            torch.Tensor: A tensor of shape (dim,) with values linearly interpolated between 0 and 1,
                clamped to the range [0, 1].
        """
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if seqlen > args.original_seq_len:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, args.original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, interleaved: bool = True) -> torch.Tensor:
    """
    Applies rotary positional embeddings to the input tensor.

    Args:
        x (torch.Tensor): Input tensor with positional embeddings to be applied.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for positional embeddings.

    Returns:
        torch.Tensor: Tensor with rotary embeddings applied.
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



class BlockIndexer(torch.nn.Module):
    def __init__(self, args: ModelArgs, chunk_size=64, init_blocks=1, local_blocks=1, topk_blocks=4):
        super().__init__()
        self.chunk_size = chunk_size
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.topk_blocks = topk_blocks
        self.kv_lora_rank = args.kv_lora_rank
        summary_dim = self.kv_lora_rank * 3
        
        self.wq_summary = Linear(args.dim, summary_dim) # Linear instead of nn.Linear to handle same fp8 logic if needed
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
        if num_blocks == 0:
            return
        kv_reshaped = kv_latent[:, :num_blocks * self.chunk_size].view(bsz, num_blocks, self.chunk_size, self.kv_lora_rank)
        kv_max = kv_reshaped.float().max(dim=2).values
        kv_min = kv_reshaped.float().min(dim=2).values
        kv_mean = kv_reshaped.float().mean(dim=2)
        kv_summary = torch.cat([kv_max, kv_min, kv_mean], dim=-1).to(kv_latent.dtype)
        start_block = start_pos // self.chunk_size
        end_block = start_block + num_blocks
        self.block_summary_cache[:bsz, start_block:end_block] = kv_summary.detach()

    def forward(self, x, start_pos):
        bsz = x.size(0)
        current_block = start_pos // self.chunk_size
        q_summary = self.wq_summary(x)
        valid_summaries = self.block_summary_cache[:bsz, :current_block + 1].to(q_summary.dtype)
        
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

    def compute_soft_bias(self, x, seqlen):
        """
        [SCA 训练核心策略 - Soft Gating]
        在 Prefill(训练) 阶段计算可导的软路由偏置，将其注入到稠密注意力中。
        """
        bsz = x.size(0)
        num_blocks = seqlen // self.chunk_size
        if num_blocks == 0:
            return None
        
        q_summary = self.wq_summary(x) # (B, S, D)
        # 读取 detach 后的缓存，确保梯度只更新路由器的参数，不破坏底层 KV 表达
        valid_summaries = self.block_summary_cache[:bsz, :num_blocks].to(q_summary.dtype) # (B, M, D)
        
        # 计算 Query 与各 Block 的打分
        match_scores = torch.einsum("bnd,bmd->bnm", q_summary, valid_summaries)
        
        if self.use_value_gate:
            v_gate = self.value_gate(valid_summaries).squeeze(-1) # (B, M)
            v_gate = v_gate.unsqueeze(1) # (B, 1, M)
            scores = match_scores * v_gate
        else:
            scores = match_scores
            
        # 归一化并缩小方差，防止 Router 的初始随机 bias 直接掩盖了正常的 Attention Logits
        router_bias = scores / math.sqrt(q_summary.size(-1)) # (B, S, M)
        
        # 将 Block 级别的偏置 (B, S, M) 展开映射到 Token 级别 (B, S, M * chunk_size)
        router_bias_token = torch.repeat_interleave(router_bias, self.chunk_size, dim=-1)
        # 裁剪掉多余的 pad 长度，对齐当前 seqlen
        router_bias_token = router_bias_token[:, :, :seqlen] # (B, S, S)
        
        return router_bias_token







class MLA(nn.Module):
    """
    Multi-Head Latent Attention (MLA) Layer.

    Attributes:
        dim (int): Dimensionality of the input features.
        n_heads (int): Number of attention heads.
        n_local_heads (int): Number of local attention heads for distributed systems.
        q_lora_rank (int): Rank for low-rank query projection.
        kv_lora_rank (int): Rank for low-rank key/value projection.
        qk_nope_head_dim (int): Dimensionality of non-positional query/key projections.
        qk_rope_head_dim (int): Dimensionality of rotary-positional query/key projections.
        qk_head_dim (int): Total dimensionality of query/key projections.
        v_head_dim (int): Dimensionality of value projections.
        softmax_scale (float): Scaling factor for softmax in attention computation.
    """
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

        # [SCA 修正 1]：零初始化输出投影，使得随机初始化的新注意力模块在最初等效于恒等映射，避免破坏预训练残差流
        with torch.no_grad():
            self.wo.weight.zero_()

        self.softmax_scale = self.qk_head_dim ** -0.5
        self.scale_fmt = args.scale_fmt
        self.use_custom_kernel = args.use_custom_kernel
        if args.max_seq_len > args.original_seq_len:
            mscale = 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale

        self.indexer = BlockIndexer(args)
        self.use_kv_offload = getattr(args, "use_kv_offload", False)

        # [SCA 修正 2]：动态适应 seq_len 的 Causal Mask，防止 npu_fusion_attention 崩溃
        self.register_buffer("causal_mask", torch.triu(torch.ones(args.max_seq_len, args.max_seq_len, dtype=torch.bool), diagonal=1), persistent=False)

        if self.use_kv_offload:
            self.kv_cache = torch.zeros(args.max_batch_size, args.max_seq_len, self.kv_lora_rank, device='cpu', pin_memory=True)
            self.pe_cache = torch.zeros(args.max_batch_size, args.max_seq_len, self.qk_rope_head_dim, device='cpu', pin_memory=True)
        else:
            self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.kv_lora_rank), persistent=False)
            self.register_buffer("pe_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.qk_rope_head_dim), persistent=False)

        self.dequant_wkv_b = None

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, is_prefill: bool):
        """
        Forward pass for the Multi-Head Latent Attention (MLA) Layer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, dim).
            start_pos (int): Starting position in the sequence for caching.
            freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
            is_prefill (bool): Flag indicating if this is the prefill stage.
        """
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
        if self.use_custom_kernel:
            # we use fp8 kv cache in actual deployment, FlashMLA on SM100 requires 656 bytes unpacked layout.
            # This replaces the original simulated caching: 512 bytes E4M3 nope + 16 bytes float32 scale + 128 bytes bfloat16 rope
            kv_fp8, kv_scale = act_quant(kv, block_size, self.scale_fmt)
            # simulated old code logic 
            kv_simulated = (kv_fp8.view(-1, block_size).float() * kv_scale.view(-1, 1)).to(kv.dtype).view_as(kv)
            if self.use_kv_offload:
                self.kv_cache[:bsz, start_pos:end_pos].copy_(kv_simulated.detach(), non_blocking=True)
            else:
                self.kv_cache[:bsz, start_pos:end_pos] = kv_simulated.detach()
        else:
            if self.use_kv_offload:
                self.kv_cache[:bsz, start_pos:end_pos].copy_(kv.detach(), non_blocking=True)
            else:
                self.kv_cache[:bsz, start_pos:end_pos] = kv.detach()
            
        # [SCA Injection] Update block summary for Prefill
        if is_prefill:
            self.indexer.update_summary(bsz, start_pos, seqlen, kv.detach())
            
        if self.use_kv_offload:
            self.pe_cache[:bsz, start_pos:end_pos].copy_(k_pe.squeeze(2).detach(), non_blocking=True)
        else:
            self.pe_cache[:bsz, start_pos:end_pos] = k_pe.squeeze(2).detach()
        
        if is_prefill:    # MHA prefill
            q = torch.cat([q_nope, q_pe], dim=-1).contiguous()
            kv = self.wkv_b(kv)
            kv = kv.view(bsz, seqlen, self.n_local_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            k = torch.cat([k_nope, k_pe.expand(-1, -1, self.n_local_heads, -1)], dim=-1).contiguous()
            v = v.contiguous()
            
            # --- [SCA 路由器梯度注入] ---
            router_bias = self.indexer.compute_soft_bias(x, seqlen)
            
            # 构建融合 Float 类型的 Attention Mask (B, 1, S, S)
            attn_mask = torch.zeros((bsz, seqlen, seqlen), dtype=q.dtype, device=q.device)
            if router_bias is not None:
                attn_mask = attn_mask + router_bias
            
            # 融合原始的 Causal Mask，将上三角设为负无穷
            causal_mask_bool = self.causal_mask[:seqlen, :seqlen]
            attn_mask = attn_mask.masked_fill(causal_mask_bool, -float('inf'))
            attn_mask = attn_mask.unsqueeze(1) # 扩展 Head 维度
            # ---------------------------
            
            # [SCA Training Fix] 判断 Mask 是否需要求导
            if attn_mask.requires_grad:
                # NPU 融合算子不支持对 Mask 求导，训练路由器时必须使用原生 SDPA 回传梯度
                import torch.nn.functional as F
                x = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), 
                    attn_mask=attn_mask, 
                    scale=self.softmax_scale
                ).transpose(1, 2)
            else:
                # 如果 Mask 不需要求导 (例如推理阶段或 Router 参数被冻结)，则安全使用极速融合算子
                try:
                    from torch_npu import npu_fusion_attention
                    x = npu_fusion_attention(
                        q, k, v,
                        head_num=self.n_local_heads,
                        input_layout="BSND",
                        atten_mask=attn_mask,
                        scale=self.softmax_scale,
                        sparse_mode=0 
                    )[0]
                except Exception as e:
                    print(f"NPU Fusion Attention failed: {e}")
                    import torch.nn.functional as F
                    x = F.scaled_dot_product_attention(
                        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), 
                        attn_mask=attn_mask,
                        scale=self.softmax_scale
                    ).transpose(1, 2)
        else:                   # MQA decode
            if self.dequant_wkv_b is None and self.wkv_b.scale is not None:
                self.dequant_wkv_b = weight_dequant(self.wkv_b.weight, self.wkv_b.scale)
            wkv_b = self.wkv_b.weight if self.dequant_wkv_b is None else self.dequant_wkv_b
            wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank)
            q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
            # [SCA Injection] Use BlockIndexer to retrieve block mask
            block_mask = self.indexer(x, start_pos)
            chunk_size = self.indexer.chunk_size
            
            # Expand to token mask
            token_mask = torch.repeat_interleave(block_mask, chunk_size, dim=-1)
            token_mask = token_mask[:, :end_pos]
            
            # Gather sparse sequences for O(1) decode attention
            sparse_kv_cache = []
            sparse_pe_cache = []
            valid_seq_lens = []
            for i in range(bsz):
                valid_idx = token_mask[i].nonzero(as_tuple=True)[0]
                if self.use_kv_offload:
                    # 【核心优化】：将 Token 级碎片化索引替换为 Block 级连续块索引
                    # 避免海量的离散内存取走导致的 PCIe 地址和 CPU 寻址惩罚
                    
                    # Ensure valid block idx does not exceed bounds (if sequence didn't hit max max_seq_len evenly)
                    max_allowed_blocks = self.kv_cache.shape[1] // chunk_size
                    valid_block_idx_cpu = block_mask[i].nonzero(as_tuple=True)[0].cpu()
                    valid_block_idx_cpu = valid_block_idx_cpu[valid_block_idx_cpu < max_allowed_blocks]
                    
                    # 按照 seqlen 切分为 chunk 去拿
                    actual_num_blocks = max_allowed_blocks
                    fetched_kv = self.kv_cache[i, :actual_num_blocks * chunk_size].view(actual_num_blocks, chunk_size, -1)[valid_block_idx_cpu]
                    fetched_pe = self.pe_cache[i, :actual_num_blocks * chunk_size].view(actual_num_blocks, chunk_size, -1)[valid_block_idx_cpu]
                    
                    # 使用一张展平版巨型 Tensor 使用 PCIe 搬运以吃满带宽
                    fetched_kv = fetched_kv.to(x.device, non_blocking=True).view(-1, self.kv_lora_rank)
                    fetched_pe = fetched_pe.to(x.device, non_blocking=True).view(-1, self.qk_rope_head_dim)
                    
                    # 截断最后一个越界的序列 (因为 token_mask 依据 end_pos 做了裁剪)
                    sparse_kv_cache.append(fetched_kv[:valid_idx.shape[0]])
                    sparse_pe_cache.append(fetched_pe[:valid_idx.shape[0]])
                else:
                    sparse_kv_cache.append(self.kv_cache[i, valid_idx])
                    sparse_pe_cache.append(self.pe_cache[i, valid_idx])
                valid_seq_lens.append(valid_idx.shape[0])
            
            min_seq_len = min(valid_seq_lens)
            if min_seq_len == 0:
                # Edge case where no history is fetched (e.g. step 0) or mask misconfigured
                sparse_kv_cache = self.kv_cache[:bsz, :0]
                sparse_pe_cache = self.pe_cache[:bsz, :0]
            else:
                sparse_kv_cache = torch.stack([sq[:min_seq_len] for sq in sparse_kv_cache], dim=0)
                sparse_pe_cache = torch.stack([sp[:min_seq_len] for sp in sparse_pe_cache], dim=0)

            # O(1) Attention
            scores = (torch.einsum("bshc,btc->bsht", q_nope, sparse_kv_cache) +
                      torch.einsum("bshr,btr->bsht", q_pe, sparse_pe_cache)) * self.softmax_scale

            scores = scores.softmax(dim=-1)
            x = torch.einsum("bsht,btc->bshc", scores, sparse_kv_cache)
            x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])
        x = self.wo(x.flatten(2))
        return x


class MLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) used as a feed-forward layer.

    Attributes:
        w1 (nn.Module): Linear layer for input-to-hidden transformation.
        w2 (nn.Module): Linear layer for hidden-to-output transformation.
        w3 (nn.Module): Additional linear layer for feature transformation.
    """
    def __init__(self, dim: int, inter_dim: int, reduce_output: bool = True):
        """
        Initializes the MLP layer.

        Args:
            dim (int): Input and output dimensionality.
            inter_dim (int): Hidden layer dimensionality.
        """
        super().__init__()
        self.w1 = ColumnParallelLinear(dim, inter_dim)
        self.w2 = RowParallelLinear(inter_dim, dim, reduce_output=reduce_output)
        self.w3 = ColumnParallelLinear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MLP layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after MLP computation.
        """
        return self.w2((F.silu(self.w1(x).float()) * self.w3(x).float()).type_as(x))


class Block(nn.Module):
    """
    Transformer block combining attention and feed-forward layers.

    Attributes:
        attn (nn.Module): Attention layer (MLA).
        ffn (nn.Module): Feed-forward network (MLP).
        attn_norm (nn.Module): Layer normalization for attention.
        ffn_norm (nn.Module): Layer normalization for feed-forward network.
    """
    def __init__(self, layer_id: int, args: ModelArgs):
        """
        Initializes the Transformer block.

        Args:
            layer_id (int): Layer index in the transformer.
            args (ModelArgs): Model arguments containing block parameters.
        """
        super().__init__()
        self.attn = MLA(args)
        self.ffn = MLP(args.dim, args.inter_dim)
        self.attn_norm = RMSNorm(args.dim)
        self.ffn_norm = RMSNorm(args.dim)

    def forward(self, x: torch.Tensor, residual: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, is_prefill: bool) -> torch.Tensor:
        """
        Forward pass for the Transformer block.

        Args:
            x (torch.Tensor): Input tensor.
            start_pos (int): Starting position in the sequence.
            freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
            is_prefill (bool): Flag indicating if this is the prefill stage.

        Returns:
            torch.Tensor: Output tensor after block computation.
        """
        if residual is None:
            x, residual = self.attn_norm(x), x
        else:
            x, residual = self.attn_norm(x, residual)
        x = self.attn(x, start_pos, freqs_cis, is_prefill)
        x, residual = self.ffn_norm(x, residual)
        x = self.ffn(x)
        return x, residual


class Transformer(nn.Module):
    """
    Transformer model with positional embeddings, multiple layers, and output projection.

    Attributes:
        max_seq_len (int): Maximum sequence length for the transformer.
        embed (nn.Module): Embedding layer for input tokens.
        layers (torch.nn.ModuleList): List of transformer blocks.
        norm (nn.Module): Layer normalization applied after all blocks.
        head (nn.Module): Output projection layer mapping to vocabulary size.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
    """
    def __init__(self, args: ModelArgs):
        """
        Initializes the Transformer model.

        Args:
            args (ModelArgs): Model arguments containing transformer parameters.
        """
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
        # lm_head in the checkpoint is stored in bf16, while the parameter here is stored in fp32 for easier computation of logits later.
        self.head = ColumnParallelLinear(args.dim, args.vocab_size)
        self.register_buffer("freqs_cis", precompute_freqs_cis(args), persistent=False)

    def forward(self, tokens: torch.Tensor, start_pos: int = 0):
        """
        Forward pass for the Transformer model.

        Args:
            tokens (torch.Tensor): Input tensor of token IDs with shape (batch_size, seq_len).
            start_pos (int, optional): Starting position in the sequence for rotary embeddings. Defaults to 0.

        Returns:
            torch.Tensor: Logits tensor of shape (batch_size, vocab_size).
        """
        seqlen = tokens.size(1)
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        is_prefill = seqlen > 1
        h, residual = self.embed(tokens), None
        for layer in self.layers:
            h, residual = layer(h, residual, start_pos, freqs_cis, is_prefill)
        h, _ = self.norm(h, residual)
        
        if self.training:
            logits = self.head(h)  # 训练时需要返回整个序列的 logits 计算 Loss
        else:
            logits = self.head(h[:, -1].float()) # 推理 Decode 阶段只取最后一个 Token
            
        if world_size > 1:
            logits = TPAllGather.apply(logits)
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
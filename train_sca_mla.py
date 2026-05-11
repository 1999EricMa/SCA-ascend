import os
import argparse
import torch
import torch_npu
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset
import torch.nn.functional as F
from transformers import AutoTokenizer
from datasets import load_dataset

from model_sca_mla import Transformer, ModelArgs

def load_qwen_safetensors(model: torch.nn.Module, ckpt_path: str, world_size: int, rank: int, is_master: bool):
    """
    专门用于加载 HuggingFace Qwen .safetensors 权重并映射到 SCA-MLA 结构的加载器。
    支持对张量进行切片以适配 Tensor Parallelism (TP)。
    """
    try:
        from safetensors.torch import load_file
    except ImportError:
        raise ImportError("Please install safetensors library: pip install safetensors")
        
    if is_master:
        print(f">>> Reading safetensors from {ckpt_path} ...")
    state_dict = load_file(ckpt_path)
    mapped_dict = {}
    
    for name, param in state_dict.items():
        # 1. 词表 Embedding (ParallelEmbedding)
        if name == "model.embed_tokens.weight":
            if world_size > 1:
                chunk_size = param.size(0) // world_size
                mapped_dict["embed.weight"] = param[rank*chunk_size : (rank+1)*chunk_size]
            else:
                mapped_dict["embed.weight"] = param
                
        # 2. LM Head (ColumnParallelLinear)
        elif name == "lm_head.weight":
            if world_size > 1:
                chunk_size = param.size(0) // world_size
                mapped_dict["head.weight"] = param[rank*chunk_size : (rank+1)*chunk_size]
            else:
                mapped_dict["head.weight"] = param
                
        # 3. 最终 Norm
        elif name == "model.norm.weight":
            mapped_dict["norm.weight"] = param
            
        # 4. Transformer 层循环映射 (跳过 self_attn 原有注意力权重)
        elif name.startswith("model.layers."):
            parts = name.split(".")
            layer_idx = parts[2]
            sub_name = ".".join(parts[3:])
            prefix = f"layers.{layer_idx}."
            
            if sub_name == "input_layernorm.weight":
                mapped_dict[prefix + "attn_norm.weight"] = param
            elif sub_name == "post_attention_layernorm.weight":
                mapped_dict[prefix + "ffn_norm.weight"] = param
            elif sub_name == "mlp.gate_proj.weight":      # ColumnParallel
                chunk_sz = param.size(0) // world_size
                mapped_dict[prefix + "ffn.w1.weight"] = param[rank*chunk_sz : (rank+1)*chunk_sz] if world_size > 1 else param
            elif sub_name == "mlp.down_proj.weight":      # RowParallel (沿输入维度切片)
                chunk_sz = param.size(1) // world_size
                mapped_dict[prefix + "ffn.w2.weight"] = param[:, rank*chunk_sz : (rank+1)*chunk_sz] if world_size > 1 else param
            elif sub_name == "mlp.up_proj.weight":        # ColumnParallel
                chunk_sz = param.size(0) // world_size
                mapped_dict[prefix + "ffn.w3.weight"] = param[rank*chunk_sz : (rank+1)*chunk_sz] if world_size > 1 else param

    missing, unexpected = model.load_state_dict(mapped_dict, strict=False)
    if is_master:
        print(f">>> Successfully grafted {len(mapped_dict)} parameters from Qwen.")
        # 预期 missing keys 应该都是注意力层的 wq_a, wq_b 等
    return model

def setup_ddp():
    """初始化昇腾分布式训练环境 (HCCL)"""
    if "LOCAL_RANK" not in os.environ:
        print("WARNING: LOCAL_RANK not set, running in single NPU mode.")
        torch.npu.set_device(0)
        return 0, 0, 1
    
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ.get("RANK", local_rank))
    world_size = int(os.environ["WORLD_SIZE"])
    
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    return global_rank, local_rank, world_size

def apply_phase_strategy(model: torch.nn.Module, phase: int):
    """
    应用多阶段训练的冻结策略
    Phase 1: 仅训练 Attention (MLA + SCA 门控)，冻结 Embedding, MLP, Norm, Head (继承知识)
    Phase 2/3: 全参解冻，进行长文本预训练或 SFT
    """
    if phase == 1:
        print(">>> [Phase 1: Attention Alignment] Freezing MLP, Embedding, Norms. Unfreezing Attention and LM Head.")
        for name, param in model.named_parameters():
            # 如果参数名包含 'attn' (即 block.attn 也就是 MLA 和 BlockIndexer) 或 'head' (输出层)
            # 必须解冻 head 才能让 loss 的梯度回传
            if ".attn." in name or "head" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
                
        # 打印验证状态
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        print(f"Trainable Params (Attention): {trainable_params / 1e6:.2f} M")
        print(f"Frozen Params (Knowledge): {frozen_params / 1e6:.2f} M")
        
    elif phase in [2, 3]:
        print(f">>> [Phase {phase}: Full Parameter Training] Unfreezing all parameters.")
        for param in model.parameters():
            param.requires_grad = True
            
    else:
        raise ValueError(f"Unknown phase: {phase}")

def get_module_training_status(model: torch.nn.Module) -> str:
    """获取各模块的训练状态与梯度范数，用于监控模块是否在正常学习"""
    groups = {"Embed": [], "MLA": [], "SCA_Indexer": [], "MLP": [], "Norm": [], "Head": []}
    for name, p in model.named_parameters():
        if "indexer" in name:
            groups["SCA_Indexer"].append(p)
        elif ".attn." in name:  
            groups["MLA"].append(p)
        elif "ffn" in name:
            groups["MLP"].append(p)
        elif "embed" in name:
            groups["Embed"].append(p)
        elif "head" in name:
            groups["Head"].append(p)
        elif "norm" in name:
            groups["Norm"].append(p)
            
    status_strs = []
    for gname, params in groups.items():
        if not params: continue
        is_trainable = any(p.requires_grad for p in params)
        if not is_trainable:
            status_strs.append(f"{gname}: Frozen")
        else:
            grads = [p.grad for p in params if p.grad is not None]
            if grads:
                total_norm = torch.norm(torch.stack([torch.norm(g.detach().float(), 2) for g in grads]), 2).item()
                status_strs.append(f"{gname}: Grad={total_norm:.4f}")
            else:
                status_strs.append(f"{gname}: NoGrad")
    return " | ".join(status_strs)

# ==========================================
# 占位数据集 (实际使用时替换为你的 Dataset)
# ==========================================
class FineWebPackedDataset(IterableDataset):
    """
    流式加载 FineWeb 数据集，并将其拼接 (Pack) 成固定长度 (seq_len) 的样本，
    极大节省 NPU 显存和内存，非常适合 Phase 1 & 2 的大规模预训练。
    """
    def __init__(self, data_path, tokenizer_path, seq_len):
        super().__init__()
        # 优先尝试作为本地目录加载 (如 parquet 格式)，如果不存在则从 HF 线上拉取
        if os.path.exists(data_path):
            self.dataset = load_dataset("parquet", data_dir=data_path, split="train", streaming=True)
        else:
            print(f"WARNING: Local data path '{data_path}' not found! Falling back to download from HuggingFace...")
            self.dataset = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
            
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.seq_len = seq_len

    def __iter__(self):
        buffer = []
        for sample in self.dataset:
            # 将文本转换为 token id，并追加 EOS 结束符
            tokens = self.tokenizer.encode(sample["text"])
            tokens.append(self.tokenizer.eos_token_id)
            buffer.extend(tokens)
            
            # 当 buffer 里的 token 数量足够时，切分出一个 batch 的序列
            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[:self.seq_len + 1]
                buffer = buffer[self.seq_len + 1:]
                
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y

def main():
    parser = argparse.ArgumentParser(description="Three-Phase Training Script for SCA-MLA on Ascend")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], required=True, 
                        help="Training Phase: 1(Align), 2(CPT), 3(SFT)")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config.json")
    parser.add_argument("--load_ckpt", type=str, default=None, help="Path to initial weights (e.g. Qwen grafted)")
    parser.add_argument("--data_path", type=str, default="dataset/fineweb/sample/10BT", help="Path to local fineweb dataset or HF name")
    parser.add_argument("--tokenizer_path", type=str, default="model/qwen3/0.6B", help="Path to the Qwen tokenizer")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--accumulate_steps", type=int, default=16, help="Number of micro-batches to accumulate before updating weights")
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--save_steps", type=int, default=500, help="Save checkpoint every X steps")
    parser.add_argument("--steps", type=int, default=0, help="Max training steps (0 means run full epoch)")
    args = parser.parse_args()

    global_rank, local_rank, world_size = setup_ddp()
    is_master = (global_rank == 0)
    
    # 1. 动态设置超参 (根据阶段)
    if args.phase == 1:
        lr = 1e-4  # 阶段 1：Attention 随机初始化，学习率大一点进行 Warmup
        args.seq_len = min(args.seq_len, 4096) # 阶段 1 不需要太长，加快迭代
    elif args.phase == 2:
        lr = 1e-5  # 阶段 2：全参 CPT，学习率适中，序列爬坡
    elif args.phase == 3:
        lr = 5e-6  # 阶段 3：SFT 指令微调，学习率较小

    if is_master:
        print("="*60)
        print(f"  Starting Phase {args.phase} Training on Ascend NPU")
        print(f"  Sequence Length: {args.seq_len} | Learning Rate: {lr}")
        print("="*60)

    # 2. 初始化模型
    model_args = ModelArgs.from_json(args.config)
    model_args.max_seq_len = args.seq_len
    
    # 强制模型在 NPU 上初始化，采用 BF16
    torch.set_default_device("npu")
    torch.set_default_dtype(torch.bfloat16)
    
    model = Transformer(model_args)
    
    # [此处插入权重加载逻辑]
    # 权重加载逻辑：自动区分 safetensors 与 pt
    if args.load_ckpt and os.path.exists(args.load_ckpt):
        if args.load_ckpt.endswith(".safetensors"):
            if is_master:
                print(f"Loading safetensors checkpoint from {args.load_ckpt}...")
            # 走自定义的映射加载器
            model = load_qwen_safetensors(model, args.load_ckpt, world_size, global_rank, is_master)
        else:
            if is_master:
                print(f"Loading generic PyTorch checkpoint from {args.load_ckpt}...")
            # 若是 Phase 1 之后保存的 .pt 权重，由于名称已对齐，直接使用 load_state_dict
            model.load_state_dict(torch.load(args.load_ckpt, map_location="cpu"), strict=False)

    # [关键修复]：对新增的 MLA 和 SCA_Indexer 进行随机初始化，防止 torch.empty 导致梯度断裂
    if is_master:
        print(">>> Initializing new MLA and SCA_Indexer parameters...")
    with torch.no_grad():
        for name, module in model.named_modules():
            # 仅匹配注意力层内部的结构
            if ".attn." in name:
                # 只初始化二维权重的 Linear 层，排除 1D 的 Norm 层
                if hasattr(module, 'weight') and module.weight is not None and module.weight.dim() == 2:
                    if "wo" not in name:  # 保持 wo 的零初始化以维持初始阶段的残差恒等
                        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if hasattr(module, 'bias') and module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    # 3. 施加参数冻结策略
    apply_phase_strategy(model, args.phase)
    
    model = model.to(f"npu:{local_rank}")

    # 4. 数据与优化器
    # 恢复默认设备为 CPU，避免 DataLoader/Sampler 在使用 CPU Generator 时发生设备冲突
    torch.set_default_device("cpu")
    dataset = FineWebPackedDataset(args.data_path, args.tokenizer_path, args.seq_len)
    # IterableDataset 不需要 shuffle=True，原生支持流式吐出数据
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    
    # 仅将 requires_grad=True 的参数传入优化器
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=0.01)
    
    # 5. 训练主循环
    model.train()
    step = 0
    optimizer.zero_grad() # 训练开始前初始化梯度
    for epoch in range(args.epochs):
            
        for batch_idx, (x, y) in enumerate(dataloader):
            if args.steps > 0 and step >= args.steps:
                break
                
            x, y = x.to(f"npu:{local_rank}"), y.to(f"npu:{local_rank}")
            
            # 广播数据，确保所有 TP rank 的输入完全一致
            if world_size > 1:
                dist.broadcast(x, src=0)
                dist.broadcast(y, src=0)

            # 前向传播 (start_pos=0，即 prefill 模式生成所有 token 特征)
            logits = model(x, start_pos=0)
            
            logits_flat = logits.view(-1, logits.size(-1))
            y_flat = y.view(-1)
            
            # 显存优化：分块计算 Loss，避免实例化巨大的 FP32 Logits 梯度张量
            chunk_size = 2048
            loss = 0.0
            for i in range(0, logits_flat.size(0), chunk_size):
                # 仅在此处将当前小块转为 float32 保证数值稳定性
                loss += F.cross_entropy(logits_flat[i:i+chunk_size].float(), y_flat[i:i+chunk_size], reduction='sum')
            loss = loss / logits_flat.size(0)
            
            # 梯度累加：按累加步数缩放 Loss，保持累加后全局梯度的量级与单 Batch 一致
            scaled_loss = loss / args.accumulate_steps
            scaled_loss.backward()
            
            # 每 accumulate_steps 次累加后进行一次权重更新
            if (batch_idx + 1) % args.accumulate_steps == 0:
                # 梯度裁剪 (防爆显存)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                # 打印日志
                # 必须在 optimizer.zero_grad() 之前打印，否则梯度会被清空，导致显示 NoGrad
                if is_master and step % 10 == 0:
                    module_status = get_module_training_status(model)
                    print(f"Epoch {epoch} | Step {step} | Total Loss: {loss.item():.4f}")
                    print(f"  -> Module Status: [ {module_status} ]")
                    
                optimizer.step()
                optimizer.zero_grad()
                
                step += 1
                
            # 显式删除大张量引用，防止与下一个 Step 的前向传播产生生命周期重叠，消除显存碎片
            del logits, logits_flat, y_flat, loss, scaled_loss
            
            # 解决 NPU 缓存分配器长期运行产生的碎片化问题 (按实际微批次频率执行清理)
            if (batch_idx + 1) % (100 * args.accumulate_steps) == 0:
                torch.npu.empty_cache()

    if is_master:
        print(f"Phase {args.phase} training complete. Saving checkpoint...")
        torch.save(model.state_dict(), f"checkpoint_phase{args.phase}.pt")

if __name__ == "__main__":
    main()
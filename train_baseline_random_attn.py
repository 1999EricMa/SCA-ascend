import os
import argparse
import contextlib
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch.utils.data import DataLoader, IterableDataset
from datasets import load_dataset

def get_module_training_status(model: torch.nn.Module) -> str:
    """获取各模块的训练状态与梯度范数"""
    groups = {"Embed": [], "Attention": [], "MLP": [], "Norm": [], "Head": []}
    for name, p in model.named_parameters():
        if "self_attn" in name:  
            groups["Attention"].append(p)
        elif "mlp" in name:
            groups["MLP"].append(p)
        elif "embed" in name:
            groups["Embed"].append(p)
        elif "lm_head" in name:
            groups["Head"].append(p)
        elif "norm" in name or "ln" in name:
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

def setup_ddp():
    """初始化分布式训练环境"""
    if "LOCAL_RANK" not in os.environ:
        return 0, 0, 1
    
    local_rank = int(os.environ["LOCAL_RANK"])
    global_rank = int(os.environ.get("RANK", local_rank))
    world_size = int(os.environ["WORLD_SIZE"])
    
    try:
        import torch_npu
        torch.npu.set_device(local_rank)
        dist.init_process_group(backend="hccl")
    except ImportError:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        
    return global_rank, local_rank, world_size

class FineWebPackedDataset(IterableDataset):
    def __init__(self, data_path, tokenizer_path, seq_len, world_size=1, rank=0):
        super().__init__()
        if os.path.exists(data_path):
            self.dataset = load_dataset("parquet", data_dir=data_path, split="train", streaming=True)
        else:
            self.dataset = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train", streaming=True)
            
        self.world_size = world_size
        self.rank = rank
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.seq_len = seq_len

    def __iter__(self):
        buffer = []
        for i, sample in enumerate(self.dataset):
            # 手动进行数据分片，避免旧版本 datasets 库不支持 shard() 方法
            if self.world_size > 1 and i % self.world_size != self.rank:
                continue
                
            tokens = self.tokenizer.encode(sample["text"])
            tokens.append(self.tokenizer.eos_token_id)
            buffer.extend(tokens)
            
            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[:self.seq_len + 1]
                buffer = buffer[self.seq_len + 1:]
                
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/mnt/turbo/mjx/model/qwen3/0.6B")
    parser.add_argument("--data_path", type=str, default="/mnt/turbo/mjx/data/fineweb/sample/10BT")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--accumulate_steps", type=int, default=16)
    parser.add_argument("--seq_len", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()

    global_rank, local_rank, world_size = setup_ddp()
    is_master = (global_rank == 0)

    try:
        import torch_npu
        device = f"npu:{local_rank}"
    except ImportError:
        device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

    if is_master:
        print(f"[*] Loading model from {args.model_path} to {device}...")
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    model = model.to(device)

    if is_master:
        print("[*] Randomizing Attention weights & Freezing non-Attention weights...")
    for name, module in model.named_modules():
        if "self_attn" in name:
            if hasattr(module, 'weight') and module.weight is not None:
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if hasattr(module, 'bias') and module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    for name, param in model.named_parameters():
        if "self_attn" in name or "lm_head" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
            
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if "cpu" not in device else None)
            
    dataset = FineWebPackedDataset(args.data_path, args.model_path, args.seq_len, world_size, global_rank)
    dataloader = DataLoader(dataset, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=0.01)
    
    model.train()
    step = 0
    optimizer.zero_grad()
    
    if is_master:
        print("[*] Starting baseline training loop...")
    for batch_idx, (x, y) in enumerate(dataloader):
        if step >= args.steps: break
        x, y = x.to(device), y.to(device)
        
        is_update_step = (batch_idx + 1) % args.accumulate_steps == 0
        # 梯度累加期间禁用 DDP 的自动同步，极大提升多卡计算效率
        sync_context = model.no_sync if (world_size > 1 and not is_update_step) else contextlib.nullcontext
        
        with sync_context():
            outputs = model(input_ids=x, labels=y)
            loss = outputs.loss
            scaled_loss = loss / args.accumulate_steps
            scaled_loss.backward()
        
        if is_update_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            if is_master and step % 10 == 0:
                base_model = model.module if world_size > 1 else model
                module_status = get_module_training_status(base_model)
                print(f"Step {step} | Loss: {loss.item():.4f} | [ {module_status} ]")
                
            optimizer.zero_grad()
            step += 1

if __name__ == "__main__":
    main()
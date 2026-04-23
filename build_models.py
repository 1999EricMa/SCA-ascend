import os
import dataclasses
import torch
import torch_npu
from model_sca_mla import ModelArgs, Transformer

def create_model(model_size: str, max_seq_len: int = 8192) -> Transformer:
    """
    根据给定的规模配置创建 Transformer 模型实例。
    统一继承 config.json 中的超参数，仅修改规模相关的层数和维度。
    """
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    base_args = ModelArgs.from_json(config_path)
    
    if model_size == "Config":
        # 直接使用 config.json 内定义的原始尺寸参数
        args = dataclasses.replace(base_args, max_seq_len=max_seq_len)
    elif model_size == "1B":
        # ~ 1B parameters
        args = dataclasses.replace(
            base_args,
            dim=2048,
            n_layers=16,
            n_heads=16,
            inter_dim=8192,
            max_seq_len=max_seq_len
        )
    elif model_size == "4B":
        # ~ 4B parameters
        args = dataclasses.replace(
            base_args,
            dim=3072,
            n_layers=32,
            n_heads=24,
            inter_dim=12288,
            max_seq_len=max_seq_len
        )
    elif model_size == "8B":
        # ~ 8B parameters
        args = dataclasses.replace(
            base_args,
            dim=4096,
            n_layers=32,
            n_heads=32,
            inter_dim=14336,
            max_seq_len=max_seq_len
        )
    elif model_size == "14B":
        # ~ 14B (10B+) parameters
        args = dataclasses.replace(
            base_args,
            dim=5120,
            n_layers=40,
            n_heads=40,
            inter_dim=13696,
            max_seq_len=max_seq_len
        )
    else:
        raise ValueError(f"未知的模型大小配置: {model_size}")

    model = Transformer(args)
    return model

def calculate_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # 配置 NPU
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("npu")
    
    # 想要测试的大小列表，加入了首个测绘从 config.json 原始读入的规模参数： Config
    sizes_to_test = ["Config", "1B", "4B", "8B", "14B"]
    
    print("="*60)
    print("      构建不同规模的基于 SCA-MLA 的大模型")
    print("      (全局基础配置依赖读取于 config.json)")
    print("="*60)
    
    for size in sizes_to_test:
        print(f"\n[*] 正在构建 [{size.upper()}] 规模的模型...")
        try:
            model = create_model(model_size=size)
            param_count = calculate_parameters(model)
            print(f"    ✅ 构建成功！总参数量: {param_count / 1_000_000:.2f} M ({param_count / 1_000_000_000:.2f} B)")
            
            # 为了避免循环构造导致 NPU 显存炸掉（OOM），构建完一个就将其从内存中释放
            del model
            torch.npu.empty_cache()
            
        except Exception as e:
            print(f"    ❌ 构建失败: {e}")

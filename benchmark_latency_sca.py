import torch
import torch_npu
import time
import dataclasses
from collections import defaultdict
import os

from model_sca_mla import Transformer, ModelArgs

def benchmark_1B_model_latency_sca():
    print("="*65)
    print("   Testing ~1B Model Latency Breakdown (Prefill & Decode)")
    print("   INCLUDING EXPLICIT SCA (Sparse Cache Attention) TIMING ")
    print("="*65)

    torch.set_default_device("npu")
    torch.set_default_dtype(torch.bfloat16)
    
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    base_args = ModelArgs.from_json(config_path)
    
    args = dataclasses.replace(
        base_args,
        dim=2048,
        n_layers=16,
        n_heads=16,
        inter_dim=8192,
        max_seq_len=8192  
    )
    
    print(f"[*] Building model with dim={args.dim}, n_layers={args.n_layers}...")
    model = Transformer(args)
    
    # 扩大 sequence length 以进行压力测试
    prefill_len = 4096
    decode_len = 1
    
    prefill_tokens = torch.randint(0, args.vocab_size, (1, prefill_len), device="npu")
    decode_tokens = torch.randint(0, args.vocab_size, (1, decode_len), device="npu")
    
    timings = defaultdict(list)
    
    def get_hook(name):
        def pre_hook(module, input):
            torch.npu.synchronize()
            module._start_time = time.time()
            
        def post_hook(module, input, output):
            torch.npu.synchronize()
            elapsed_ms = (time.time() - module._start_time) * 1000.0
            timings[name].append(elapsed_ms)
        return pre_hook, post_hook
    
    model.embed.register_forward_pre_hook(get_hook("1. Embedding")[0])
    model.embed.register_forward_hook(get_hook("1. Embedding")[1])
    
    for i, layer in enumerate(model.layers):
        layer.register_forward_pre_hook(get_hook(f"2. Layer {i:02d} (Total)")[0])
        layer.register_forward_hook(get_hook(f"2. Layer {i:02d} (Total)")[1])
        
        layer.attn.register_forward_pre_hook(get_hook(f"   - Layer {i:02d} MLA")[0])
        layer.attn.register_forward_hook(get_hook(f"   - Layer {i:02d} MLA")[1])
        
        layer.ffn.register_forward_pre_hook(get_hook(f"   - Layer {i:02d} FFN")[0])
        layer.ffn.register_forward_hook(get_hook(f"   - Layer {i:02d} FFN")[1])
        
        # 注册 SCA 的前向传播钩子 (用于监控 Decode 阶段的 Indexer 耗时)
        layer.attn.indexer.register_forward_pre_hook(get_hook(f"   - Layer {i:02d} SCA Indexer")[0])
        layer.attn.indexer.register_forward_hook(get_hook(f"   - Layer {i:02d} SCA Indexer")[1])

    model.norm.register_forward_pre_hook(get_hook("3. RMSNorm")[0])
    model.norm.register_forward_hook(get_hook("3. RMSNorm")[1])
    
    model.head.register_forward_pre_hook(get_hook("4. LM Head")[0])
    model.head.register_forward_hook(get_hook("4. LM Head")[1])
    
    def run_tests(phase_name, tokens, start_pos, num_runs=20):
        print(f"\n[*] Running warmup for {phase_name}...")
        for _ in range(3):
            with torch.no_grad():
                model(tokens, start_pos=start_pos)
                
        timings.clear()
        
        print(f"[*] Running benchmark for {num_runs} iterations ({phase_name})...")
        torch.npu.synchronize()
        total_start = time.time()
        
        for _ in range(num_runs):
            with torch.no_grad():
                model(tokens, start_pos=start_pos)
                
        torch.npu.synchronize()
        total_avg = (time.time() - total_start) * 1000.0 / num_runs
        
        print("\n" + "-"*65)
        print(f"   {phase_name} Latency Breakdown (Avg {num_runs} runs, Seq={tokens.size(1)})")
        print("-" * 65)
        
        for k, v_list in sorted(timings.items()):
            avg_ms = sum(v_list) / len(v_list)
            # 对于 prefill, indexer.forward 不会被调用，因此不会有记录
            print(f"{k:30s}: {avg_ms:8.3f} ms")
            
        print("-" * 65)
        print(f"Total {phase_name} Avg Time     : {total_avg:8.3f} ms / pass")
    
    # 模拟 Prefill (start_pos = 0)
    run_tests("PREFILL", prefill_tokens, start_pos=0, num_runs=20)
    
    # 模拟 Decode (start_pos = prefill_len)
    run_tests("DECODE", decode_tokens, start_pos=prefill_len, num_runs=20)

if __name__ == "__main__":
    benchmark_1B_model_latency_sca()

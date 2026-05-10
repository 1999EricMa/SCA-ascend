export PYTORCH_NPU_ALLOC_CONF=max_split_size_mb:128
torchrun --nproc_per_node=16 train_sca_mla.py \
    --phase 1 \
    --config config.json \
    --load_ckpt /mnt/turbo/mjx/model/qwen3/0.6B/model.safetensors \
    --data_path /mnt/turbo/mjx/data/fineweb/sample/10BT \
    --tokenizer_path /mnt/turbo/mjx/model/qwen3/0.6B \
    --seq_len 4096 \
    --batch_size 2
#!/bin/bash
# =============================================================================
# DP-LoRA Fine-tuning Launch Script (v3 - multi-GPU DDP)
#
# Usage:
#   bash dp.sh
#
# Or manually:
#   CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 train_dp.py --config your.yaml
# =============================================================================

# ===== GPU settings =====
export CUDA_VISIBLE_DEVICES=0,1

# ===== Memory optimization =====
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128

# NCCL: raise timeout to avoid false timeouts during long eval/save
export NCCL_TIMEOUT=1800000     # 30 minutes (milliseconds)
export NCCL_BLOCKING_WAIT=1

# ===== Config path =====
CONFIG_PATH="configs/dp/LLaDA-8B-Base-pretrained-pretraining-lora-1024-dp-20-mimir-arxiv.yaml"
NUM_GPUS=2

echo "============================================"
echo "DP-LoRA for LLaDA-8B  (v3 - ${NUM_GPUS}-GPU DDP)"
echo "Config: ${CONFIG_PATH}"
echo "GPUs:   ${CUDA_VISIBLE_DEVICES}"
echo "============================================"

# Check GPU status
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

# ===== Launch =====
# torchrun sets MASTER_ADDR, MASTER_PORT, RANK, LOCAL_RANK, WORLD_SIZE
torchrun \
  --nnodes=1 \
  --nproc-per-node=${NUM_GPUS} \
  --rdzv-backend=c10d \
  --rdzv-endpoint=localhost:0 \
  train_dp.py \
  --config ${CONFIG_PATH}

echo "Training finished!"

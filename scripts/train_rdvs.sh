#!/usr/bin/env bash
set -euo pipefail

# Run from the SAM-CAP directory. Every path can be overridden by the caller.
DATA_PREFIX="${DATA_PREFIX:-./data}"
SAM2_CKPT="${SAM2_CKPT:-./sam2.1_hiera_large.pt}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
LOGPATH="${LOGPATH:-exps/RDVS/full}"
PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES

mkdir -p "${LOGPATH}"

"${PYTHON}" train.py \
    --data_prefix "${DATA_PREFIX}" \
    --task RDVS \
    --sam2_config configs/sam2.1/sam2.1_hiera_l.yaml \
    --sam2_ckpt "${SAM2_CKPT}" \
    --frame_length 16 \
    --num_video_queries 8 \
    --epoch 120 \
    --batch_size 1 \
    --base_lr 0.00001 \
    --num_patterns 64 \
    --lora_rank 8 \
    --dilation_rates 1 2 3 \
    --encoder_mode full \
    --prompt_mode pattern \
    --enable_memory \
    --supervision none \
    --logpath "${LOGPATH}" \
    "$@"

#!/usr/bin/env bash
set -euo pipefail

# Run from the SAM-CAP directory. CHECKPOINT is the trained SAM-CAP weights.
DATA_PREFIX="${DATA_PREFIX:-./data}"
SAM2_CKPT="${SAM2_CKPT:-./sam2.1_hiera_large.pt}"
CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to a trained SAM-CAP checkpoint}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/RDVS}"
GT_ROOT="${GT_ROOT:-${DATA_PREFIX}/RDVS/test}"
METRICS_PATH="${METRICS_PATH:-${OUTPUT_ROOT}/metrics.csv}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES

mkdir -p "${OUTPUT_ROOT}"
inference_args=()
if [[ -n "${MAX_VIDEOS:-}" ]]; then
    inference_args+=(--max_videos "${MAX_VIDEOS}")
fi

"${PYTHON}" inference.py \
    --data_prefix "${DATA_PREFIX}" \
    --task RDVS \
    --sam2_config configs/sam2.1/sam2.1_hiera_l.yaml \
    --sam2_ckpt "${SAM2_CKPT}" \
    --load_path "${CHECKPOINT}" \
    --num_patterns 64 \
    --num_video_queries 8 \
    --lora_rank 8 \
    --dilation_rates 1 2 3 \
    --encoder_mode full \
    --prompt_mode pattern \
    --enable_memory \
    --mem_stride 1 \
    --output_root "${OUTPUT_ROOT}" \
    "${inference_args[@]}" \
    "$@"

"${PYTHON}" evaluate.py \
    --gt_root "${GT_ROOT}" \
    --pred_root "${OUTPUT_ROOT}" \
    --save_path "${METRICS_PATH}" \
    --gt_dir ground-truth

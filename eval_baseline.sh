#!/bin/bash
# Script to evaluate the baseline Diffusion Policy model

# Activate robodiff environment (required for mujoco_py)
source $(conda info --base)/etc/profile.d/conda.sh
conda activate robodiff

# Set paths
CHECKPOINT_DIR="data/outputs/2025.11.06/04.20.22_train_diffusion_unet_hybrid_square_image/checkpoints"
OUTPUT_DIR="eval_baseline_output"

# Choose checkpoint (options: latest.ckpt, epoch=0050-val_loss=0.052.ckpt, epoch=0100-val_loss=0.106.ckpt)
# Using epoch=0050 as it has the best validation loss
CHECKPOINT="${CHECKPOINT_DIR}/epoch=0050-val_loss=0.052.ckpt"

# Device (change if needed)
DEVICE="cuda:0"

echo "=========================================="
echo "Evaluating Baseline Diffusion Policy Model"
echo "=========================================="
echo "Environment: robodiff"
echo "Checkpoint: ${CHECKPOINT}"
echo "Output directory: ${OUTPUT_DIR}"
echo "Device: ${DEVICE}"
echo "=========================================="
echo ""

# Run evaluation
python eval.py \
    --checkpoint "${CHECKPOINT}" \
    --output_dir "${OUTPUT_DIR}" \
    --device "${DEVICE}"

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "Results saved to: ${OUTPUT_DIR}/eval_log.json"
echo "=========================================="


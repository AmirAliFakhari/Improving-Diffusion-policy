#!/bin/bash
# Script to evaluate Method 1 (staged training) model

# Activate robodiff environment (required for mujoco_py)
source $(conda info --base)/etc/profile.d/conda.sh
conda activate robodiff

# Set paths
METHOD1_DIR="data/outputs/2025.10.31/18.13.53_train_method1_staged_unet_hybrid_square_image"
CHECKPOINT="${METHOD1_DIR}/policy_stage_2.pt"
OUTPUT_DIR="eval_method1_output"

# Device (change if needed)
DEVICE="cuda:0"

echo "=========================================="
echo "Evaluating Method 1 (Staged Training) Model"
echo "=========================================="
echo "Environment: robodiff"
echo "Checkpoint: ${CHECKPOINT}"
echo "Output directory: ${OUTPUT_DIR}"
echo "Device: ${DEVICE}"
echo "=========================================="
echo ""

# Run evaluation
python eval_method1.py \
    --checkpoint "${CHECKPOINT}" \
    --output_dir "${OUTPUT_DIR}" \
    --device "${DEVICE}"

echo ""
echo "=========================================="
echo "Evaluation complete!"
echo "Results saved to: ${OUTPUT_DIR}/eval_log.json"
echo "=========================================="


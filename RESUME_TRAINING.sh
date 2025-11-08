#!/bin/bash
# Resume Method 1 training from where it crashed (stage 6)

echo "========================================================================"
echo "RESUMING METHOD 1 TRAINING"
echo "========================================================================"
echo ""
echo "This will:"
echo "  ✓ Load existing checkpoints for stages 0-5"
echo "  ✓ Skip training for those stages"
echo "  ✓ Continue training from stage 6 onwards"
echo "  ✓ Use improved memory management (guides on CPU during eval)"
echo "  ✓ Handle evaluation errors gracefully"
echo ""
echo "========================================================================"
echo ""

cd /home/mjm/diffusion_policy_2d

# Activate conda environment
source $(conda info --base)/etc/profile.d/conda.sh
conda activate robodiff

# Resume training using the same output directory
# The workspace will automatically detect and load existing checkpoints
python train.py \
  --config-name=train_method1_staged_unet_hybrid_workspace \
  task=square_image \
  training.device=cuda:0 \
  training.num_epochs=10 \
  training.eval_min_stage=6 \
  logging.project=diffusion_comparison_logs \
  logging.tags='["method1","square","resumed"]' \
  hydra.run.dir=data/outputs/2025.11.07/22.38.37_train_method1_staged_unet_hybrid_square_image

echo ""
echo "========================================================================"
echo "Training complete!"
echo "========================================================================"




# Method 1 Training Summary

## Current Status: ✅ Training Resumed Successfully

**Date**: November 8, 2025  
**Output Directory**: `data/outputs/2025.11.07/22.38.37_train_method1_staged_unet_hybrid_square_image`

---

## Training Progress

### Completed Stages: 0-13 ✅
- **Stages 0-5**: Trained with old code (checkpoint bug present, files 2GB-7.2GB)
- **Stages 6-13**: Trained with fixed code (checkpoint bug fixed, all 2GB)
- All stages completed 10 epochs each
- Training losses converging properly
- Checkpoints saved successfully

### Currently Training: Stage 14+ 🔄
- **Stage 14**: Now training (resumed after crash)
- **Stage 15**: Pending
- **Total stages**: 16 (horizon=16, stages 0-15)

---

## Issues Encountered and Fixed

### 1. ✅ Checkpoint Size Growth Bug (FIXED)
**Problem**: Checkpoints grew from 2GB to 7.2GB due to recursive `guide_policy` saving.

**Fix**: 
- Renamed `self.guide_policy` → `self._guide_policy` (private attribute)
- Overrode `state_dict()` to exclude `_guide_policy.*` keys
- Added `load_state_dict()` override for backward compatibility
- Added property accessors for external code

**Result**: Stages 6-13 all 2GB ✅

### 2. ✅ Device Mismatch Error (FIXED)
**Problem**: `RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cpu and cuda:0!`

**Root Cause**: When evaluation moved guide policies to CPU for memory management, they weren't properly restored to GPU before being used as guides for the next stage.

**Fix**: Added explicit device restoration after evaluation (lines 413-423):
```python
# Ensure the policy itself and entire guide chain are on the training device
policy.to(device)
current_guide = policy.guide_policy
while current_guide is not None:
    current_guide.to(device)
    current_guide = current_guide.guide_policy if hasattr(current_guide, 'guide_policy') else None
```

**Result**: Stage 8+ training correctly ✅

### 3. ✅ Evaluation OOM During Training (WORKAROUND)
**Problem**: Evaluation at end of each stage was causing OOM/BrokenPipeError, especially for later stages with long guide chains.

**Workaround**: Disabled evaluation during training by setting `eval_min_stage: 999`

**Rationale**:
- Evaluations were failing anyway due to memory constraints
- Training checkpoints are what matter most
- Can run evaluation separately after training completes
- Avoids training crashes

**Result**: Training continues smoothly without eval crashes ✅

---

## Configuration

### Training Parameters
```yaml
horizon: 16                    # Train stages 0-15
n_obs_steps: 2
n_action_steps: 8
num_epochs: 10                 # Per stage
device: cuda:0
use_ema: True                  # EMA enabled
eval_min_stage: 999            # Evaluation disabled during training
```

### Model Architecture
```yaml
down_dims: [512, 1024, 2048]
diffusion_step_embed_dim: 128
num_train_timesteps: 100
num_inference_steps: 100
```

---

## Next Steps

### 1. Complete Training
- Let stages 14-15 finish training
- Expected completion: ~1-2 hours
- Monitor: Check logs in `logs_stage_14.json.txt` and `logs_stage_15.json.txt`

### 2. Run Evaluation
After training completes, evaluate all stages using `eval_method1.py`:

```bash
# Evaluate a specific stage (e.g., stage 13)
python eval_method1.py \
  --checkpoint data/outputs/2025.11.07/22.38.37_train_method1_staged_unet_hybrid_square_image \
  --stage 13 \
  --output eval_stage13_results \
  --device cuda:0
```

**Recommended**: Evaluate stages 6-15 (trained with all fixes)

### 3. Compare with Baseline
Compare Method 1 results with the baseline diffusion policy trained on the same task.

---

## Files and Locations

### Checkpoints
```
policy_stage_0.pt  ... policy_stage_13.pt  (completed)
policy_stage_14.pt ... policy_stage_15.pt  (in progress/pending)
```

### Training Logs
```
logs_stage_0.json.txt  ... logs_stage_13.json.txt  (completed)
logs_stage_14.json.txt ... logs_stage_15.json.txt  (in progress/pending)
```

### WandB Logs
- Project: `diffusion_comparison_logs`
- Latest run: `run-20251108_124655-vzwa0jtp`
- Metrics logged: train_loss, val_loss, learning rate, stage_index

---

## Key Code Changes

### Modified Files
1. **`diffusion_policy/policy/diffusion_unet_hybrid_method1_policy.py`**
   - Checkpoint bug fix (lines 169-203)
   - Device management improvements

2. **`diffusion_policy/workspace/train_method1_staged_unet_hybrid_workspace.py`**
   - Device restoration after evaluation (lines 413-423)
   - GPU memory management
   - Error handling for evaluation failures

3. **`diffusion_policy/config/train_method1_staged_unet_hybrid_workspace.yaml`**
   - `eval_min_stage: 999` (disable eval during training)
   - `use_ema: True` (EMA enabled)

---

## Verification Checklist

- [x] Checkpoint sizes correct (2GB for stages 6-13)
- [x] Device mismatch error fixed
- [x] Training progressing without crashes
- [x] EMA enabled and working
- [x] WandB logging functional
- [x] Backward compatibility for old checkpoints
- [ ] Complete training for all 16 stages
- [ ] Run evaluation on trained models
- [ ] Compare with baseline

---

## Notes

- **Evaluation during training**: Disabled to avoid OOM. Run separately after training.
- **Checkpoint compatibility**: Old checkpoints (stages 0-5) can still be loaded despite the naming change.
- **Memory management**: Guide policies moved to CPU during evaluation to save GPU memory.
- **Training stability**: No issues observed after fixes applied (stages 6-13 completed successfully).



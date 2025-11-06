# Bug #2 Fix Summary

## What Was Wrong

### The Critical Bug in `conditional_sample()` (Line 232)

**Original Code:**
```python
guide_pred = self.guide_policy.model(
    guide_trajectory, t_batch,
    local_cond=guide_local_cond,
    global_cond=guide_global_cond
)
```

This called the guide's **raw neural network model** directly, which was only trained on a single action index.

### Why This Broke Everything

**Training Process:**
- Stage 0: Learns to predict action at index 0
- Stage 1: Learns to predict action at index 1 (loss only computed on index 1)
- ...
- Stage 13: Learns to predict action at index 13 (loss only computed on index 13)

Each stage's model was trained with the assumption that earlier actions would come from properly functioning guide policies.

**Broken Inference:**
```
Stage 13 inference:
├─ Calls Stage12.model() directly
│  └─ Stage 12's model tries to predict ALL actions 0-12
│      But it was only trained on action index 12!
│      → Actions 0-11: GARBAGE (never trained)
│      → Action 12: Maybe okay
└─ Actions 13-15: Stage 13's model predicts
```

**Result:** Robot receives garbage actions → 0% success rate

### Why Validation Loss Looked Good

Validation only measured: *"Can Stage 13 denoise action at index 13?"*

Answer: **YES!** (val_loss ~0.003)

Validation did NOT measure: *"Can Stage 12's raw model predict actions 0-11?"*

Answer: **NO!** Those indices were never trained.

## The Fix

### New Code (Lines 208-222, 235-238)

**Pre-compute guide trajectory ONCE before diffusion loop:**
```python
# PRE-COMPUTE guide trajectory once before diffusion loop (CRITICAL FIX)
guide_trajectory_final = None
if self.guide_policy is not None:
    with torch.no_grad():
        # Recursively call guide's conditional_sample to get its full output
        # This properly leverages the chain: Stage 12 -> Stage 11 -> ... -> Stage 0
        guide_trajectory_final = self.guide_policy.conditional_sample(
            condition_data=condition_data,
            condition_mask=condition_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            generator=generator,
            **kwargs
        )

# Then in diffusion loop:
if guide_trajectory_final is not None:
    # Use the guide's FULL output (which recursively used its own guides)
    trajectory = torch.where(cond2d_mask, guide_trajectory_final, trajectory)
```

### How It Works Now

```
Stage 13 inference:
├─ Calls Stage12.conditional_sample() (FULL pipeline)
│  ├─ Stage 12 calls Stage11.conditional_sample()
│  │  ├─ Stage 11 calls Stage10.conditional_sample()
│  │  │  └─ ... recursive chain to Stage 0
│  │  └─ Stage 11 predicts action 11 using Stage 10's output
│  └─ Stage 12 predicts action 12 using Stage 11's output
└─ Stage 13 predicts actions 13-15 using Stage 12's output
```

**Each stage now uses its properly trained guide chain!**

## Performance Impact

### Computational Cost

**Before (broken):**
- Stage 13: 1 diffusion loop (100 steps)
- Total model calls: ~100

**After (fixed):**
- Stage 13: 1 diffusion loop (100 steps)
  - Calls Stage 12: 1 diffusion loop (100 steps)
    - Calls Stage 11: 1 diffusion loop (100 steps)
      - ... (recursive)
- Total model calls: ~100 × (stage_index + 1)

For Stage 13: ~1,400 model calls instead of ~100 (14x slower)

**This is necessary** - the models were trained assuming this recursive structure.

### Expected Inference Time

- **Before fix:** ~5-10 seconds per control cycle
- **After fix:** ~70-140 seconds per control cycle for Stage 13

The evaluation with 50 episodes and 400 steps each will take significantly longer, but this is the correct implementation.

## Expected Results

### Before Fix
- All stages (0-13): **0% success rate**
- Validation loss: Good (~0.003)
- Inference: Garbage actions from broken guide chain

### After Fix
- **Stage 13 should work now!** (Unknown exact performance, but > 0%)
- Validation loss: Still good (~0.003)
- Inference: Proper recursive guide chain

### Limitations Even With Fix

**Stage 13 still has issues:**
1. Actions 14-15 not explicitly trained (only index 13)
2. Exposure bias still present (validation is open-loop, inference is closed-loop)
3. 13-stage cascade still compounds errors

**Stage 15 should work much better** because all 16 action indices will have been trained.

## Next Steps

1. **Evaluate Stage 13 with fix:** Running now in `eval_stage13_with_fix/`
2. **Wait for Stage 15 training to complete:** ~2 more stages
3. **Evaluate Stage 15 with fix:** Should see much better results
4. **Compare with baseline:** Baseline gets ~74% success

## Files Modified

- `diffusion_policy/policy/diffusion_unet_hybrid_method1_policy.py`:
  - Lines 174-275: Fixed `conditional_sample()` method
  - Added recursive guide chain call before diffusion loop
  - Replaced per-timestep guide model calls with pre-computed guide output

## Testing

Running evaluation now:
```bash
python eval_method1_stage13_fixed.py --stage 13 --output eval_stage13_with_fix --device cuda:0
```

This builds the full guide chain (Stages 0→13) and evaluates with proper recursion.

Check results in: `eval_stage13_with_fix/eval_log.json`

---

**Bottom Line:** The bug prevented the guide policy chain from working at all. With the fix, each stage now properly uses its predecessors, which should dramatically improve performance from 0% to something meaningful.



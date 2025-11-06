# Method 1 Bug Diagnosis

## The Critical Bug Found

### Location
`diffusion_policy/policy/diffusion_unet_hybrid_method1_policy.py`, line 232-236 in `conditional_sample` method

### The Problem

During inference, when Stage K uses its guide policy (Stage K-1) to condition earlier timesteps, it calls:

```python
guide_pred = self.guide_policy.model(
    guide_trajectory, t_batch,
    local_cond=guide_local_cond,
    global_cond=guide_global_cond
)
```

This **only calls the guide's raw neural network model**, not the guide's full sampling pipeline!

### Why This Is Broken

**Stage 13 inference (stage_index=13):**
1. Wants to predict actions 0-15
2. Should condition actions 0-12 using Stage 12's predictions
3. Calls `Stage12.model()` directly
4. **BUT**: Stage 12's model was trained to predict action 12, assuming actions 0-11 come from Stage 11!
5. **Stage 11 is never consulted!** The recursive chain is broken.

**Expected behavior:**
- Stage 13 should call `Stage12.conditional_sample()`, which would:
  - Use Stage 11's predictions for actions 0-10
  - Use Stage 11's model for action 11
  - Use Stage 10's predictions (via Stage 11's guide) for actions 0-9
  - ... (recursive chain all the way to Stage 0)

**Actual behavior:**
- Stage 13 calls `Stage12.model()` directly
- Stage 12's model tries to predict all actions without consulting its guide
- This breaks the staged conditioning that the models were trained with

### Why Training Succeeded But Inference Failed

**During Training:**
- Each stage learns to predict its specific action index
- Loss is only computed on that specific index (line 409: `loss_mask_k = (arange_h == idx.unsqueeze(1))`)
- The guide's raw model output is used for conditioning, which matches what happens during training

**During Inference (closed-loop rollout):**
- The policy needs to predict **all** actions 0-15, not just one index
- But each stage's model was only trained to be good at its specific index
- When Stage 12's model is called directly (without its guide), it's being asked to predict actions it wasn't trained for
- Compounding errors: Stage 13 uses bad predictions from Stage 12, which used bad predictions from itself (not from Stage 11), etc.

### The Fix

Replace line 232-244 with a recursive call to the guide's `conditional_sample`:

```python
if self.guide_policy is not None:
    with torch.no_grad():
        # Recursively use guide's full sampling pipeline
        guide_pred_full = self.guide_policy.conditional_sample(
            condition_data=condition_data,
            condition_mask=condition_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            generator=generator
        )
        # Use guide's output for earlier timesteps
        trajectory = torch.where(cond2d_mask, guide_pred_full, trajectory)
```

But wait - this would make inference **extremely slow** because it's recursive! Stage 13 would call Stage 12, which calls Stage 11, ..., which calls Stage 0. And this happens at every diffusion timestep!

With 100 diffusion steps:
- Stage 0: 100 model calls
- Stage 1: 100 + 100*100 = 10,100 model calls
- Stage 13: exponential explosion!

### Alternative Interpretation

Maybe the design intention was different? Let me reconsider...

Actually, looking at the training loss (line 409), each stage only learns its specific index. So maybe the intention was:
- Stage 0 learns action 0
- Stage 1 learns action 1 (given Stage 0's model output for action 0)
- ...
- Stage 13 learns action 13 (given Stage 12's model output for actions 0-12)

If this is the case, then during inference, we should:
1. Run Stage 0 to get action 0
2. Run Stage 1 (using Stage 0's output) to get action 1
3. ...
4. Run Stage 15 to get action 15

But currently, we only run Stage 13 once, expecting it to produce actions 0-13. That's wrong!

### Verification Needed

Check what the evaluation code actually does - does it use the final stage (13) policy, or does it somehow use all stages sequentially?



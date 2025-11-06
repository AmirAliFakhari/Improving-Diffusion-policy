# Method 1 Deep Analysis: The Fundamental Flaw

## Training Stage K (e.g., Stage 5)

### Input
- Ground truth actions: `[a0, a1, a2, ..., a15]`
- Observations: `obs`
- Guide policy: Stage K-1 (e.g., Stage 4)

### Training Procedure

1. **Add noise to entire trajectory**:
   ```python
   noisy_trajectory = scheduler.add_noise(clean_trajectory, noise, timestep_t)
   # Shape: [batch, 16, action_dim]
   ```

2. **Get guide prediction for ALL indices**:
   ```python
   guide_pred = guide_policy.model(noisy_trajectory, timestep_t, obs)
   # Stage 4's model outputs predictions for ALL indices 0-15
   # But Stage 4 was only trained with loss on index 4!
   ```

3. **Convert guide prediction to prev_sample**:
   ```python
   prior_traj = scheduler.step(guide_pred, timestep_t, noisy_trajectory).prev_sample
   ```

4. **Condition earlier indices (0 to K-1) with guide**:
   ```python
   conditioned_input = torch.where(cond2d_mask, prior_traj, noisy_trajectory)
   # For Stage 5: indices 0-4 come from Stage 4's prediction
   #              indices 5-15 remain noisy
   ```

5. **Predict with Stage K's model**:
   ```python
   pred = model(conditioned_input, timestep_t, obs)
   ```

6. **Compute loss ONLY on index K**:
   ```python
   loss_mask = (indices == K) & (~obs_mask)
   loss = MSE(pred[loss_mask], target[loss_mask])
   ```

## The Critical Question

**Stage 4's model was trained with loss ONLY on index 4. How can it provide good predictions for indices 0-3?**

### Possible Interpretations

#### Interpretation A: U-Net Side Effects (LIKELY WRONG)
The U-Net architecture naturally produces outputs for all indices due to its convolutional structure. Even though only index 4 was trained, indices 0-3 might be "reasonable" as side effects.

**Problem**: This is a HUGE assumption! The network has no gradient signal for indices 0-3, so they'll likely be garbage.

#### Interpretation B: Cascaded Conditioning (WHAT I THINK WAS INTENDED)
Maybe the authors intended for Stage 4's model to ITSELF use Stage 3's guidance, which uses Stage 2's, etc. This would create a cascade:
- Stage 5 uses Stage 4's guidance
- Stage 4 uses Stage 3's guidance
- ...
- Stage 0 has no guidance

**Problem**: This requires recursive calling during both training and inference, which the current code does NOT do!

#### Interpretation C: Implementation is Simply Wrong
The training code has a bug - it should be conditioning each stage's training with the FULL cascade of guides, not just the immediate predecessor.

## Evidence from the Code

Looking at `compute_loss()` line 399-408:
```python
if self.guide_policy is not None:
    guide_pred = self.guide_policy.model(noisy_trajectory, ...)
else:
    guide_pred = self.model(noisy_trajectory, ...)
```

This calls `guide_policy.model()` directly - just the raw network, NOT `guide_policy.conditional_sample()` or any recursive mechanism.

This suggests **Interpretation A** is what's implemented, but it's fundamentally flawed.

## Why Method 1 Gets 0% Success

1. **Stage 0**: Trained on index 0 only
   - Indices 1-15: Garbage (never trained)

2. **Stage 1**: Trained on index 1, using Stage 0's guidance
   - Stage 0's model outputs garbage for indices 0
   - Stage 1 learns index 1 conditioned on garbage
   - Indices 2-15: Garbage

3. **Stage 2-15**: Same cascade of garbage

4. **Inference**: 
   - Even with perfect training on each index individually
   - The guide predictions are all garbage
   - The final policy produces random actions
   - Robot fails completely → 0%

## The Missing Piece

For Method 1 to work, we'd need ONE of:

### Option 1: Train each model on ALL indices
- Stage K trained with loss on ALL indices 0-K (not just K)
- Then guide predictions would be good for all earlier indices
- But this defeats the purpose of staged training!

### Option 2: Recursive guide calling
- During training: Stage K calls Stage K-1's full inference, which calls Stage K-2, etc.
- This would be VERY slow (exponential blowup)
- Not what the current code does

### Option 3: Different architecture
- Use an architecture where predictions naturally generalize
- E.g., autoregressive models that predict index k given indices 0:k-1
- The current U-Net doesn't have this property

## Conclusion

**Method 1 as implemented is fundamentally broken.** The training procedure assumes guide models will provide good predictions for indices they never trained on, which is unrealistic.

The 0% success across all stages (even Stage 15 with all indices trained) is expected given this flaw.

## What Could Fix It?

1. **Redesign training**: Have each stage train on ALL indices up to its index
2. **Different architecture**: Use truly autoregressive models
3. **Abandon Method 1**: Use standard diffusion (which works - baseline gets 74%)

The current implementation cannot be fixed without fundamental architectural changes.



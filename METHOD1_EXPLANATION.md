# How Method 1 (Staged Training) Works - Detailed Explanation

## Overview

Method 1 is a **staged training approach** that trains separate models for each position in the action sequence. Instead of training one model to predict all actions at once, it trains multiple specialized models, one for each time step.

## Key Concept: Action Sequence Decomposition

In diffusion policy, you need to predict a sequence of actions:
```
actions = [action[0], action[1], action[2], ..., action[H-1]]
```
where `H` is the horizon (e.g., H=3 means 3 actions).

**Method 1 splits this into stages:**
- Stage 0: Learns to predict `action[0]`
- Stage 1: Learns to predict `action[1]` (while using Stage 0 for `action[0]`)
- Stage 2: Learns to predict `action[2]` (while using Stage 1 for `action[0,1]`)
- ... and so on

## Training Process (Step by Step)

### Stage 0 Training

1. **Create Stage 0 Policy:**
   ```python
   policy_0 = DiffusionUnetHybridMethod1Policy(
       stage_index=0,
       guide_policy=None  # No guide needed for first stage
   )
   ```

2. **Training Loss (line 405-407):**
   ```python
   loss_mask = (arange_h == 0)  # Only compute loss at index 0
   ```
   - The model sees the FULL action sequence `[action[0], action[1], action[2]]`
   - But loss is computed **ONLY** at position 0
   - The model learns: "Given observations, predict action[0]"

3. **Result:** Stage 0 model can predict `action[0]` well

### Stage 1 Training

1. **Create Stage 1 Policy:**
   ```python
   policy_1 = DiffusionUnetHybridMethod1Policy(
       stage_index=1,
       guide_policy=policy_0  # Use Stage 0 as guide!
   )
   ```

2. **Training Process (lines 412-434):**
   - During training, for each batch:
     a. Add noise to the full trajectory: `[action[0], action[1], action[2]]`
     b. **Use guide_policy (Stage 0) to predict action[0]:**
        ```python
        guide_pred = guide_policy.model(noisy_trajectory, timesteps, ...)
        guide_prev = scheduler.step(guide_pred, ...).prev_sample
        ```
     c. **Replace indices < 1 with guide prediction:**
        ```python
        cond2d_mask = (arange_h < 1)  # Mask for index 0
        conditioned_input = torch.where(cond2d_mask, guide_prev, noisy_trajectory)
        ```
        This means: `conditioned_input[0] = guide_prev[0]` (from Stage 0)
     d. **Stage 1 model predicts on this conditioned input**
     e. **Loss computed ONLY at index 1:**
        ```python
        loss_mask = (arange_h == 1)  # Only index 1
        ```

3. **What Stage 1 learns:**
   - "Given observations AND a good action[0] (from Stage 0), predict action[1]"
   - Stage 1 doesn't need to learn action[0] - it uses Stage 0's prediction!

### Stage 2 Training

1. **Create Stage 2 Policy:**
   ```python
   policy_2 = DiffusionUnetHybridMethod1Policy(
       stage_index=2,
       guide_policy=policy_1  # Use Stage 1 as guide!
   )
   ```

2. **Training Process:**
   - Similar to Stage 1, but:
     a. Stage 1 (guide) predicts both `action[0]` and `action[1]`
     b. These are used to condition Stage 2's input
     c. Stage 2 learns to predict `action[2]` given good `action[0,1]`
     d. Loss computed ONLY at index 2

## Inference Process (How Actions Are Generated)

### During Evaluation (with all stages loaded):

1. **Start with random noise:**
   ```python
   trajectory = [random_noise, random_noise, random_noise]
   ```

2. **For each diffusion timestep `t`:**
   
   a. **Apply observation conditioning** (standard diffusion)
   
   b. **If guide_policy exists (Stage 2 has Stage 1 as guide):**
      - Stage 1 (guide) predicts: `[action[0], action[1], ???]`
      - Stage 2 uses Stage 1's predictions for indices 0 and 1
      - Stage 2 predicts: `[from_stage1, from_stage1, action[2]]`
   
   c. **After all diffusion steps:**
      - Final trajectory: `[action[0], action[1], action[2]]`
      - All actions are properly predicted!

### The Key Code (lines 214-241):

```python
if self.guide_policy is not None:
    # Get guide prediction for earlier timesteps
    guide_pred = self.guide_policy.model(trajectory, t_batch, ...)
    guide_prev = scheduler.step(guide_pred, ...).prev_sample
    
    # Condition earlier timesteps with guide policy
    trajectory = torch.where(cond2d_mask, guide_prev, trajectory)
```

**What this does:**
- `cond2d_mask` = mask for indices < stage_index
- For Stage 2: `cond2d_mask = [True, True, False]` (indices 0,1 are True)
- `trajectory[0,1]` gets replaced with `guide_prev[0,1]` from Stage 1
- `trajectory[2]` stays as Stage 2's prediction

## Why This Approach?

### Advantages:
1. **Focused Learning:** Each stage focuses on ONE position → easier to learn
2. **Progressive Refinement:** Later stages build on earlier ones
3. **Better Loss:** Loss computed only where model is responsible

### Disadvantages:
1. **More Models:** Need H models instead of 1
2. **More Training Time:** Train H stages sequentially
3. **More Memory:** Need to load all stages for evaluation

## The Problem We Fixed

**Old Evaluation:**
- Only loaded Stage 2
- `guide_policy = None`
- Stage 2 couldn't predict action[0] and action[1]
- Result: `[random_noise, random_noise, action[2]]` → Robot fails!

**Fixed Evaluation:**
- Loads all stages: Stage 0 → Stage 1 → Stage 2
- Chains them: Stage 1 uses Stage 0, Stage 2 uses Stage 1
- Stage 2 can now predict all actions: `[action[0], action[1], action[2]]` → Robot succeeds!

## Summary

Method 1 works by:
1. **Training:** Each stage learns ONE position in the sequence
2. **Guiding:** Later stages use earlier stages to fill in previous positions
3. **Inference:** All stages work together to generate the complete sequence

It's like having specialists:
- Stage 0 = specialist for first action
- Stage 1 = specialist for second action (knows Stage 0's work)
- Stage 2 = specialist for third action (knows Stage 0 and 1's work)

All specialists work together during evaluation!


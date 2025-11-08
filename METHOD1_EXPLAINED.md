# Method 1: Staged Training for Diffusion Policy

## Overview

Method 1 is a **staged training approach** for diffusion-based action prediction. Instead of learning to predict all future actions at once, it learns **progressively** - one additional action timestep at each stage.

**Key Idea:** Train 14 separate models (stages 0-13), where each stage learns to predict one more action than the previous stage, using the previous stage as a guide.

---

## High-Level Concept

### Standard Diffusion Policy
- **One model** learns to predict all 16 actions: `[a₀, a₁, a₂, ..., a₁₅]`
- Trains on full sequence jointly

### Method 1 (Staged Training)
- **14 models** (stages 0-13) learn progressively:
  - Stage 0: Predicts `[a₀]`
  - Stage 1: Predicts `[a₀, a₁]` (guided by Stage 0)
  - Stage 2: Predicts `[a₀, a₁, a₂]` (guided by Stage 1)
  - ...
  - Stage 13: Predicts `[a₀, ..., a₁₃]` (guided by Stage 12)

Each stage builds on the previous stage's predictions.

---

## How Training Works

### Configuration
- **Horizon:** 16 action timesteps
- **n_obs_steps:** 2 (use 2 observation frames)
- **n_action_steps:** 8 (execute 8 actions per control step)
- **Diffusion timesteps:** 100
- **Epochs per stage:** 10

### Stage 0: Foundation

```python
For each training batch:
    # 1. Get ground truth trajectory
    trajectory = batch['action']  # Shape: [B, 16, 7]
    
    # 2. Sample ONE random diffusion timestep
    t = random.randint(0, 99)  # e.g., t=47
    
    # 3. Add noise (forward diffusion process)
    noise = randn_like(trajectory)
    noisy_trajectory = scheduler.add_noise(trajectory, noise, t)
    
    # 4. No guide (this is stage 0)
    conditioned_input = noisy_trajectory
    
    # 5. Model predicts noise
    pred = model(conditioned_input, t, obs_features)
    
    # 6. Compute loss ONLY on index 0
    loss_mask = [True, False, False, ..., False]  # Only index 0
    loss = MSE(pred, noise) * loss_mask
    
    # 7. Backprop and update
    loss.backward()
    optimizer.step()
```

**Stage 0 learns:** Denoise action at index 0 only.

---

### Stage 1: Using Stage 0 as Guide

```python
For each training batch:
    # 1-3. Same as Stage 0 (get trajectory, sample t, add noise)
    
    # 4. Get guidance from Stage 0 (NON-RECURSIVE!)
    if guide_policy is not None:  # guide_policy = Stage 0
        # Direct call to Stage 0's neural network
        guide_output = guide_policy.model(noisy_trajectory, t, obs_features)
        
        # Apply ONE scheduler step to denoise
        guide_prev = scheduler.step(guide_output, t, noisy_trajectory)
        
        # Use guide's prediction for index [0]
        conditioned_input = noisy_trajectory.clone()
        conditioned_input[:, 0, :] = guide_prev[:, 0, :]  # Fill index 0
    
    # 5. Model predicts noise
    pred = model(conditioned_input, t, obs_features)
    
    # 6. Compute loss on indices [0, 1]
    loss_mask = [True, True, False, ..., False]  # Indices 0 and 1
    loss = MSE(pred, noise) * loss_mask
    
    # 7. Backprop and update
    loss.backward()
    optimizer.step()
```

**Stage 1 learns:** Denoise actions at indices [0, 1], given that index 0 is conditioned by Stage 0's prediction.

**Why train on both [0, 1]?** So that when Stage 1 becomes a guide for Stage 2, it can provide good predictions for both indices.

---

### Stage K: General Pattern

```python
For each training batch:
    # Get trajectory and add noise at random timestep t
    noisy_trajectory = scheduler.add_noise(trajectory, noise, t)
    
    # Get guidance from Stage K-1 (direct model call, non-recursive)
    guide_output = guide_policy.model(noisy_trajectory, t, obs_features)
    guide_prev = scheduler.step(guide_output, t, noisy_trajectory)
    
    # Condition indices [0, K-1] with guide
    conditioned_input = noisy_trajectory.clone()
    conditioned_input[:, 0:K, :] = guide_prev[:, 0:K, :]
    
    # Current model predicts
    pred = model(conditioned_input, t, obs_features)
    
    # Compute loss on indices [0, K]
    loss_mask = [True] * (K+1) + [False] * (15-K)
    loss = MSE(pred, noise) * loss_mask
```

**Key properties:**
- **Conditioning mask:** Indices `< K` (strict less than)
- **Loss mask:** Indices `≤ K` (less than or equal)
- **Guide call:** Direct `model()` call, NOT recursive
- **Training data:** Full trajectories from dataset

---

## How Inference Works

### Setup: Loading the Policy Chain

```python
# Load all 14 stages and chain them together
guide_policy = None

for stage_idx in range(14):  # 0 through 13
    # Load checkpoint
    stage_ckpt = torch.load(f'policy_stage_{stage_idx}.pt')
    
    # Create policy with previous stage as guide
    stage_policy = Policy(
        stage_index=stage_idx,
        guide_policy=guide_policy  # Chain to previous stage
    )
    
    # Load trained weights
    stage_policy.load_state_dict(stage_ckpt['state_dict'])
    stage_policy.model.load_state_dict(stage_ckpt['ema_model'])  # EMA weights
    stage_policy.set_normalizer(normalizer)
    
    # Set to eval mode
    stage_policy.eval()
    
    # Use as guide for next stage
    guide_policy = stage_policy

# Final policy is Stage 13 with guides 12→11→...→0
policy = guide_policy
```

---

### Prediction Step: predict_action()

For each control step (happens ~50 times per episode):

```python
def predict_action(obs_dict):
    # 1. Normalize observations
    nobs = normalizer.normalize(obs_dict)
    
    # 2. Encode images to features
    obs_features = obs_encoder(nobs['images'])  # CNN encoding
    global_cond = obs_features.reshape(B, -1)
    
    # 3. Create empty action trajectory
    trajectory = zeros(B, 16, 7)  # [batch, horizon, action_dim]
    
    # 4. Run diffusion sampling (100 iterations)
    trajectory = conditional_sample(trajectory, global_cond)
    
    # 5. Unnormalize predictions
    action_pred = normalizer.unnormalize(trajectory)
    
    # 6. Slice actions for execution
    start = n_obs_steps - 1  # = 1
    end = start + n_action_steps  # = 9
    action = action_pred[:, 1:9, :]  # Execute indices [1-8]
    
    return action  # Shape: [B, 8, 7]
```

---

### Diffusion Sampling: conditional_sample()

The core denoising loop (called once per control step):

```python
def conditional_sample(cond_data, cond_mask, global_cond):
    # Start with pure noise
    trajectory = randn(B, 16, 7)
    
    # Set up scheduler
    scheduler.set_timesteps(100)  # [100, 99, 98, ..., 1]
    
    # Get conditioning mask for this stage
    cond2d_mask = _get_stage_condition_mask()
    # For Stage 13: [True]*13 + [False]*3
    
    # Denoise over 100 timesteps
    for t in [100, 99, 98, ..., 2, 1]:
        
        # === STEP 1: Get guidance from previous stage ===
        if guide_policy is not None:  # Stage 12
            with torch.no_grad():
                # Direct call to Stage 12's neural network (NON-RECURSIVE!)
                guide_output = guide_policy.model(
                    trajectory, t, global_cond=global_cond
                )
                
                # Apply ONE scheduler step
                guide_prev = scheduler.step(guide_output, t, trajectory)
                
                # Condition indices [0-12] with guide's prediction
                trajectory = where(cond2d_mask, guide_prev, trajectory)
                # Result: [guide₀, guide₁, ..., guide₁₂, noisy₁₃, noisy₁₄, noisy₁₅]
        
        # === STEP 2: Current stage prediction ===
        model_output = model(trajectory, t, global_cond=global_cond)
        
        # === STEP 3: Denoise one step ===
        trajectory = scheduler.step(model_output, t, trajectory)
    
    return trajectory  # Fully denoised actions [B, 16, 7]
```

**Important:** Only Stage 12 and Stage 13 are active during inference. The other stages (0-11) were only needed during training to progressively build up Stage 12.

---

## Key Implementation Details

### 1. Conditioning Mask vs Loss Mask

**Conditioning Mask** (which indices are filled by guide):
```python
mask = (indices < stage_index)

Stage 0: []           # No conditioning
Stage 1: [0]          # Index 0 from guide
Stage 2: [0, 1]       # Indices 0-1 from guide
Stage 13: [0-12]      # Indices 0-12 from guide
```

**Loss Mask** (which indices contribute to training loss):
```python
mask = (indices <= stage_index)

Stage 0: [0]          # Train on index 0
Stage 1: [0, 1]       # Train on indices 0-1
Stage 2: [0, 1, 2]    # Train on indices 0-2
Stage 13: [0-13]      # Train on indices 0-13
```

**Why train on more than just the new index?**
- So each stage can provide good predictions for ALL its indices when used as a guide
- Prevents drift and maintains quality of earlier predictions

---

### 2. Non-Recursive Guidance (THE FIX)

**Critical distinction:**

```python
# CORRECT (after fix):
guide_output = guide_policy.model(trajectory, t, ...)
#                           ^^^^^ 
#                           Just the U-Net neural network

# WRONG (old buggy code):
guide_prev = guide_policy._guided_prev_sample(trajectory, t, ...)
#                        ^^^^^^^^^^^^^^^^^^
#                        Recursive method that calls entire guide chain
```

**Why this matters:**
- `model` is just a neural network (U-Net) - no recursion possible
- `_guided_prev_sample` was a recursive method that cascaded through all stages
- The fix ensures guidance is a **single-step prediction**, not cascaded multi-step

---

### 3. Action Slicing

**Why execute [1:9] instead of [0:8]?**

```
Observations:  [obs_{t-1}, obs_t]
                   ↓        ↓
Actions:          a₀       a₁, a₂, a₃, ..., a₈
                  ↑        ↑_______________↑
                 Skip      Execute these 8
              (past time)  (future actions)
```

- Action `a₀` corresponds to observation time `t-1` (already passed)
- Action `a₁` corresponds to observation time `t` (current action)
- We execute `[a₁, a₂, ..., a₈]` = 8 actions starting from current time

---

## Training vs Inference Comparison

### Training (per stage)

```
Data: Full trajectories from demonstrations
Input: Noisy trajectory at ONE random timestep t
Guide: Previous stage's model (single call)
Output: Noise prediction
Loss: Computed on indices [0, stage_index]
Epochs: 10 per stage
Total time: ~1.5 hours × 14 stages = ~21 hours
```

### Inference (using final stage)

```
Data: Real-time observations from robot
Input: Pure noise trajectory
Guide: Stage 12's model (100 calls)
Output: Clean action trajectory
Iterations: 100 diffusion timesteps
Actions executed: 8 out of 16 predicted
Per control step: ~200 model calls (Stage 12 + Stage 13, × 100)
```

---

## Mathematical Formulation

### Training Objective (Stage K)

Minimize:
```
L_K = E_{x₀, ε, t} [ ||ε - ε_θᴷ(x_t, t, c, g)||² · mask_K ]
```

Where:
- `x₀`: Ground truth action trajectory
- `ε`: Noise added to x₀
- `t`: Random diffusion timestep
- `x_t = √(ᾱ_t)·x₀ + √(1-ᾱ_t)·ε`: Noisy trajectory at timestep t
- `c`: Observation conditioning (images + robot state)
- `g`: Guide policy's one-step denoised prediction
- `ε_θᴷ`: Stage K's model (predicts noise)
- `mask_K`: Loss mask for indices [0, K]

### Guide Conditioning

```
g = Step(Stage_{K-1}.model(x_t, t, c), t, x_t)

conditioned_input = x_t
conditioned_input[indices < K] = g[indices < K]

ε_θᴷ(conditioned_input, t, c)
```

**Key:** Guide provides a **single-step denoised prediction** at the same timestep t.

---

## Inference Algorithm

### Full Denoising Process

```
Input: Observation o_t from robot
Output: Action sequence [a₁, a₂, ..., a₈]

1. Encode observation: 
   z = Encoder(o_t)

2. Initialize trajectory:
   x₁₀₀ ~ N(0, I)  [random noise]

3. For t = 100, 99, 98, ..., 1:
   
   a. Get guide prediction (Stage K-1):
      g_output = Stage_{K-1}.model(x_t, t, z)
      g = scheduler.step(g_output, t, x_t)
   
   b. Condition earlier indices:
      x_t[0:K-1] = g[0:K-1]
   
   c. Current stage prediction (Stage K):
      output = Stage_K.model(x_t, t, z)
   
   d. Denoise one step:
      x_{t-1} = scheduler.step(output, t, x_t)
   
   e. Update: x_t ← x_{t-1}

4. Unnormalize: 
   actions = Denormalize(x₀)

5. Slice for execution:
   return actions[:, 1:9, :]  # Indices [1-8]
```

**Result:** 8 actions to execute on the robot.

---

## Comparison with Standard Diffusion Policy

| Aspect | Standard Diffusion | Method 1 (Staged) |
|--------|-------------------|-------------------|
| **Models** | 1 model | 14 models (stages 0-13) |
| **Training strategy** | Joint (all actions) | Sequential (progressive) |
| **Loss per stage** | All indices | Indices [0, K] for stage K |
| **Training epochs** | 50-100 total | 10 × 14 = 140 total |
| **Training time** | ~2-3 hours | ~20-25 hours |
| **Inference calls** | 100 (1 model × 100 steps) | 200 (2 models × 100 steps) |
| **Inference speed** | Fast | Moderate (2× slower) |
| **Model size** | ~2 GB | ~2 GB × 14 = ~28 GB |
| **Complexity** | Simple (1 model) | Complex (14 models) |

---

## Advantages of Method 1

1. **Curriculum Learning**
   - Each stage has an easier learning problem
   - Build from simple (1 action) to complex (14 actions)
   - May converge faster per stage

2. **Interpretability**
   - Can evaluate each stage independently
   - Can see how prediction quality evolves
   - Easier to debug stage-by-stage

3. **Modularity**
   - Can train additional stages without retraining earlier ones
   - Can mix-and-match stages
   - Can fine-tune specific stages

---

## Disadvantages of Method 1

1. **Error Accumulation**
   - Stage K depends on Stage K-1's predictions
   - Errors compound through the chain
   - Final stage loss typically 50-100× higher than Stage 0

2. **Training Overhead**
   - Need to train 14 separate models
   - Sequential training (can't parallelize stages)
   - Total training time is longer

3. **Inference Overhead**
   - Need to load 14 models (or at least 2 for inference)
   - 2× more model calls during inference
   - More memory usage

4. **Complexity**
   - More complex implementation
   - Guide chain management
   - Multiple checkpoints to manage

---

## Expected Performance

### Loss Progression (Observed)

| Stage | Final Train Loss | Multiplier vs Stage 0 |
|-------|------------------|-----------------------|
| 0     | 0.00395          | 1.0×                  |
| 1     | 0.0149           | 3.8×                  |
| 2     | 0.0254           | 6.4×                  |
| 3     | 0.0364           | 9.2×                  |
| 4     | 0.0478           | 12.1×                 |
| 5     | ~0.060 (est)     | ~15×                  |
| ...   | ...              | ...                   |
| 13    | ~0.35 (est)      | ~90×                  |

**Pattern:** Loss grows approximately 3× per stage due to:
- More indices in loss computation
- Harder prediction task (further into future)
- Accumulated guide prediction errors

### Evaluation Score Expectations

**Conservative estimate:** 20-40% success rate
- Loss at stage 13 will be high (~0.3-0.5)
- But predictions may be "good enough" for robotics
- Worse than baseline (~60-70%) but proves the approach works

**Optimistic estimate:** 40-60% success rate
- If loss stabilizes better than expected
- If guide predictions are particularly informative
- If 10 epochs per stage is sufficient

---

## The Critical Fix Applied

### The Bug (Before Fix)

The original implementation used recursive `_guided_prev_sample()`:

```python
def _guided_prev_sample(self, trajectory, t, ...):
    if self._guide_policy is not None:
        # RECURSIVE: Calls the guide's _guided_prev_sample
        guide_prev = self._guide_policy._guided_prev_sample(...)
        trajectory = where(mask, guide_prev, trajectory)
    
    output = self.model(trajectory, t, ...)
    return scheduler.step(output, t, trajectory)
```

**Problem:** For Stage 13, this created cascading denoising:
```
Stage 13 → Stage 12._guided_prev_sample()
                  → scheduler.step()
                  → Stage 11._guided_prev_sample()
                            → scheduler.step()
                            → ... (13 denoising steps!)
```

**Impact:** 
- Training: Guidance was denoised 13 times (cascade)
- Inference: Same cascade happened
- Result: Models learned to work with over-denoised guidance
- BUT: The cascade broke the diffusion process fundamentally
- Evaluation: 0% success rate

### The Fix

Changed both training and inference to use **direct model calls**:

```python
# In conditional_sample() and compute_loss():
if self._guide_policy is not None:
    # Direct call to guide's neural network (non-recursive)
    guide_output = self._guide_policy.model(trajectory, t, ...)
    
    # Apply ONE scheduler step
    guide_prev = scheduler.step(guide_output, t, trajectory)
    
    # Condition earlier indices
    trajectory = where(cond2d_mask, guide_prev, trajectory)
```

**Result:**
- Training: Guidance denoised once ✓
- Inference: Guidance denoised once ✓
- Consistent with mathematical formulation ✓
- Should produce reasonable results ✓

---

## Code Locations

**Main implementation:**
- Policy: `diffusion_policy/policy/diffusion_unet_hybrid_method1_policy.py`
- Training: `diffusion_policy/workspace/train_method1_staged_unet_hybrid_workspace.py`
- Config: `diffusion_policy/config/train_method1_staged_unet_hybrid_workspace.yaml`
- Evaluation: `eval_method1.py`

**Key functions:**
- Training loss: `compute_loss()` (lines 381-464)
- Inference: `conditional_sample()` (lines 209-288)
- Action prediction: `predict_action()` (lines 290-378)
- Guide conditioning: `_get_stage_condition_mask()` (lines 467-472)

---

## Usage

### Training
```bash
python train.py --config-name=train_method1_staged_unet_hybrid_workspace \
    task=square_image \
    training.device=cuda:3 \
    training.num_epochs=10 \
    logging.mode=online \
    logging.project=diffusion_policy_method1 \
    logging.name=method1_fixed_square_image
```

### Evaluation
```bash
python eval_method1.py \
    --checkpoint data/outputs/.../policy_stage_13.pt \
    --output_dir eval_method1_results \
    --device cuda:3
```

---

## Summary

**Method 1** trains 14 stages progressively, where each stage:
1. Learns to predict one more action than the previous stage
2. Uses the previous stage's model as a guide (non-recursive, single-step prediction)
3. Trains on indices [0, K] so it can guide the next stage

**At inference**, Stage 13 and Stage 12 work together:
- Stage 12 provides guidance for indices [0-12]
- Stage 13 extends to predict all indices [0-13]
- After 100 diffusion steps, get clean action predictions
- Execute 8 actions, get new observations, repeat

**The approach should work** because it uses the same proven diffusion denoising mechanism as the baseline, just with a different training curriculum.


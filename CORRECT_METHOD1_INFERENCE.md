# Correct Method 1 Inference Implementation

## The Problem

Method 1 policy was implemented with ONLY training code (`compute_loss`), but NO inference code (`conditional_sample`, `predict_action`).

## Training Procedure (from compute_loss)

```python
# At a SINGLE random timestep t:
if guide_policy is not None:
    guide_pred = guide_policy.model(noisy_trajectory, t, ...)
else:
    guide_pred = self.model(noisy_trajectory, t, ...)

# Convert to prev_sample
prior_traj = scheduler.step(guide_pred, t, noisy_trajectory).prev_sample

# Condition earlier indices (< stage_index) with guide
conditioned_input = torch.where(cond2d_mask, prior_traj, noisy_trajectory)

# Predict with current model
pred = self.model(conditioned_input, t, ...)
```

## Correct Inference (conditional_sample)

Must match training - at EACH diffusion timestep:

```python
def conditional_sample(self, condition_data, condition_mask, local_cond=None, global_cond=None, generator=None, **kwargs):
    model = self.model
    scheduler = self.noise_scheduler
    
    trajectory = torch.randn(size=condition_data.shape, dtype=condition_data.dtype, 
                            device=condition_data.device, generator=generator)
    
    scheduler.set_timesteps(self.num_inference_steps)
    
    # Create mask for staged conditioning
    device = trajectory.device
    batch_size = trajectory.shape[0]
    horizon = trajectory.shape[1]
    idx = torch.full((batch_size,), self.stage_index, device=device).long()
    arange_h = torch.arange(0, horizon, device=device).unsqueeze(0).expand(batch_size, horizon)
    cond2d_mask = (arange_h < idx.unsqueeze(1)).unsqueeze(-1).expand(batch_size, horizon, trajectory.shape[-1])
    
    for t in scheduler.timesteps:
        # 1. Apply observation conditioning
        trajectory[condition_mask] = condition_data[condition_mask]
        
        # 2. Get guide prediction at THIS timestep (not recursive!)
        if self.guide_policy is not None:
            with torch.no_grad():
                guide_pred = self.guide_policy.model(trajectory, t, 
                                                    local_cond=local_cond, 
                                                    global_cond=global_cond)
                # Convert to prev_sample
                guide_prev = scheduler.step(guide_pred, t, trajectory).prev_sample
                
                # Condition earlier indices with guide
                trajectory = torch.where(cond2d_mask, guide_prev, trajectory)
        
        # 3. Predict with current model
        model_output = model(trajectory, t, local_cond=local_cond, global_cond=global_cond)
        
        # 4. Step to next timestep
        trajectory = scheduler.step(model_output, t, trajectory, generator=generator, **kwargs).prev_sample
    
    # Finally enforce observation conditioning
    trajectory[condition_mask] = condition_data[condition_mask]
    
    return trajectory
```

## Key Points

1. **NOT recursive**: We call `guide_policy.model()` (single step), NOT `guide_policy.conditional_sample()` (full loop)
2. **Matches training**: Same logic as `compute_loss` - guide gives one-step prediction at each diffusion timestep
3. **Simple**: No exponential blowup - each diffusion step calls guide once

## The Remaining Question

**Why does guide.model() work for earlier indices if it was only trained on its own index?**

This is the fundamental design flaw of Method 1! Each stage's model was trained to predict ONLY its index, assuming earlier indices come from the guide. But during inference, we ask guide.model() to predict ALL indices, which it never learned!

**Potential solutions:**
1. Train each stage's model on ALL indices (not just its own)
2. Use a different architecture where models naturally generalize
3. Method 1 is fundamentally flawed and won't work

Let's implement the correct inference first and see if it works at all...



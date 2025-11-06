# Fairness Analysis: Method1 vs Baseline Diffusion Policy

## Your Current Configuration

```bash
python train.py \
  --config-name=train_method1_staged_unet_hybrid_workspace \
  task=square_image \
  exp_name=method1_fair_square_h16_a8 \
  horizon=16 n_action_steps=8 n_obs_steps=2 \
  policy.num_inference_steps=100 \
  policy.noise_scheduler.num_train_timesteps=100 \
  training.device=cuda:0 \
  training.seed=42
```

## Critical Differences Found

### ❌ **NOT FAIR - Missing Learning Rate Warmup**

**Baseline (train_diffusion_unet_hybrid_workspace.yaml):**
- `lr_scheduler: cosine`
- `lr_warmup_steps: 500`
- Uses `get_scheduler()` with warmup support

**Method1 (train_method1_staged_unet_hybrid_workspace.yaml):**
- Uses `CosineAnnealingLR` directly (line 97 in workspace)
- **NO warmup steps** - starts at full learning rate immediately
- This can cause training instability and worse convergence

**Impact:** Method1 may converge slower or less stably without warmup.

---

### ❌ **NOT FAIR - Missing EMA (Exponential Moving Average)**

**Baseline:**
- `use_ema: True`
- Uses `EMAModel` for model averaging
- EMA typically improves final performance

**Method1:**
- **No EMA** - uses raw model weights only
- This is a significant training technique difference

**Impact:** Method1 may have worse final performance without EMA smoothing.

---

### ⚠️ **POTENTIALLY UNFAIR - Epoch Count**

**Baseline:**
- `num_epochs: 150` (total)

**Method1:**
- `num_epochs: 50` (per stage)
- With `horizon=16`, this means 16 stages × 50 epochs = **800 total epochs**

**Analysis:** Method1 actually trains MORE epochs, but distributed across stages. This could be:
- **Fair:** If you're comparing total training time/compute
- **Unfair:** If you're comparing convergence quality (Method1 gets more training)

**Recommendation:** Consider matching total training steps or compute budget.

---

### ✅ **FAIR - Matching Parameters**

These match correctly:
- `horizon: 16` ✓
- `n_obs_steps: 2` ✓
- `n_action_steps: 8` ✓
- `batch_size: 64` ✓
- `lr: 1.0e-4` ✓
- `optimizer: AdamW` with same betas/eps/weight_decay ✓
- `num_inference_steps: 100` ✓
- `num_train_timesteps: 100` ✓
- `noise_scheduler` parameters (beta_start, beta_end, beta_schedule) ✓
- Policy architecture (down_dims, kernel_size, n_groups, etc.) ✓
- `amp: False` ✓

---

## Recommendations for Fair Comparison

### Option 1: Add Warmup to Method1 (Recommended)

Modify the workspace to add warmup:

```python
# In train_method1_staged_unet_hybrid_workspace.py line 97
# Change from:
lr_scheduler = CosineAnnealingLR(optimizer, T_max=cfg.training.num_epochs)

# To:
from diffusion_policy.model.common.lr_scheduler import get_scheduler
lr_scheduler = get_scheduler(
    'cosine',
    optimizer=optimizer,
    num_warmup_steps=cfg.training.get('lr_warmup_steps', 500),
    num_training_steps=len(train_dataloader) * cfg.training.num_epochs
)
```

And add to config:
```yaml
training:
  lr_warmup_steps: 500
```

### Option 2: Remove Warmup from Baseline

For a truly fair comparison, you could remove warmup from baseline too, but this is less recommended as warmup is a standard practice.

---

### Option 3: Add EMA to Method1

Add EMA support to Method1 workspace (more complex, requires modifying the training loop).

---

## Summary

**Current Status: ⚠️ NOT FULLY FAIR**

**Missing:**
1. ❌ Learning rate warmup (500 steps)
2. ❌ EMA (Exponential Moving Average)

**Different but potentially acceptable:**
- Epoch count (Method1 trains more total epochs)

**To make it fair, you should:**
1. Add `lr_warmup_steps: 500` to Method1 config
2. Modify Method1 workspace to use warmup-enabled scheduler
3. Consider adding EMA (optional but recommended)

Would you like me to help modify the Method1 workspace to add these features?


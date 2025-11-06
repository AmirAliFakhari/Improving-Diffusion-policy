# If Stage 8 Gets 0%: What This Means

## The Critical Test

**Stage 8** is the perfect test case:
- ✅ All executed actions (0-7) are trained
- ✅ No untrained actions in the execution window
- ✅ Should work if implementation is correct

**If Stage 8 = 0%**, this eliminates:
- ❌ "Incomplete training" hypothesis
- ❌ "Untrained actions executed" hypothesis
- ❌ "Missing inference code" hypothesis (we fixed that)

## What 0% Would Mean

### Hypothesis 1: Guide Prediction Quality is Too Poor (MOST LIKELY)

**The Problem:**
- Stage 8 uses Stage 7's guide for actions 0-6
- Stage 7 was trained ONLY on action index 7
- Stage 7's model must predict actions 0-6, which it never explicitly learned
- Even with shared conv parameters, predictions for untrained indices are garbage

**Evidence:**
- Validation loss is good (0.003-0.004) - but only measures index-specific denoising
- No validation of guide predictions for other indices
- Cascade: Stage 7's garbage → Stage 8's garbage → robot fails

**Solution:**
- Train each stage on ALL indices up to its index (not just one)
- Or use a different architecture that naturally generalizes

### Hypothesis 2: Implementation Still Has Bugs

**Possible Issues:**
1. **Device mismatch**: Guide policies not on correct device
2. **Normalizer mismatch**: Guide and current policy use different normalizers
3. **Shape mismatch**: Guide predictions have wrong shape
4. **Conditioning bug**: Guide predictions not properly applied

**How to Check:**
- Add debug prints to see actual action values
- Check if actions are all zeros or NaN
- Verify guide predictions are reasonable

### Hypothesis 3: Training/Inference Mismatch

**The Problem:**
- Training: Guide provides one-step prediction at random timestep
- Inference: Guide provides one-step prediction at EVERY timestep
- The guide model might behave differently when called repeatedly vs once

**Evidence:**
- Training loss decreases (model learns)
- But inference fails (distribution shift)

**Solution:**
- Use teacher forcing during inference (use ground truth for guide)
- Or train with inference-like procedure

### Hypothesis 4: Method 1 is Fundamentally Broken

**The Core Issue:**
Staged training with single-index loss cannot work because:
- Each stage assumes its guide provides good predictions
- But guides were never trained to provide good predictions
- The assumption is false from the start

**This would mean:**
- Method 1 cannot be fixed without fundamental redesign
- Need to either:
  - Train each stage on all indices (defeats purpose)
  - Use different architecture (autoregressive, not U-Net)
  - Abandon Method 1 entirely

## What to Do If Stage 8 = 0%

### Step 1: Verify Actions Are Actually Generated
```python
# Check if actions are reasonable
print(f"Action range: [{actions.min():.3f}, {actions.max():.3f}]")
print(f"Action mean: {actions.mean():.3f}")
print(f"Action std: {actions.std():.3f}")
```

If actions are all zeros, NaN, or constant → implementation bug

### Step 2: Check Guide Predictions Directly
```python
# Test Stage 7's model on its own
stage7_actions = stage7_policy.predict_action(obs)
# Check if predictions for indices 0-6 are reasonable
```

If guide predictions are garbage → Hypothesis 1 confirmed

### Step 3: Test with Ground Truth Guide
```python
# Use ground truth actions for guide (teacher forcing)
# If this works → guide quality is the problem
```

### Step 4: Compare with Baseline
- Baseline gets 74% with same architecture
- If Method 1 gets 0% → staged training is the problem
- Not the architecture, not the task, just the method

## My Prediction

**If Stage 8 = 0%**, I believe it's **Hypothesis 1**: Guide prediction quality is too poor.

**Why:**
- Each stage's model optimizes for ONE index only
- Shared conv parameters provide SOME signal for other indices
- But not enough - predictions are too noisy/garbage
- Cascade of 8 stages amplifies errors
- Final actions are completely wrong

**The Fix Would Require:**
- Redesigning training to supervise all indices
- Or using a fundamentally different architecture
- Method 1 as currently designed cannot work

## Alternative: Check If There's Still a Bug

Before concluding Method 1 is broken, let's verify:
1. Are actions actually being generated? (not all zeros)
2. Are guide policies being called correctly?
3. Are predictions reasonable in magnitude?
4. Is there a shape/device/normalizer mismatch?

If all checks pass but still 0% → Method 1 is fundamentally flawed.



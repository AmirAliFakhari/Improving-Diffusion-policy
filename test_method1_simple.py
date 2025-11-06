"""
Simple test: Load a Method 1 checkpoint and see what it predicts
"""
import torch
import json
import sys

checkpoint_path = "data/outputs/2025.11.06/19.20.30_train_method1_staged_unet_hybrid_square_image/policy_stage_0.pt"

print("="*70)
print("SIMPLE METHOD 1 TEST")
print("="*70)

# Load checkpoint
print(f"\nLoading: {checkpoint_path}")
ckpt = torch.load(checkpoint_path, map_location='cpu')

print(f"\nCheckpoint keys: {list(ckpt.keys())}")

if 'state_dict' in ckpt:
    state_dict = ckpt['state_dict']
    print(f"\nState dict has {len(state_dict)} parameters")
    
    # Show first few keys
    print(f"\nFirst 10 parameter keys:")
    for i, key in enumerate(list(state_dict.keys())[:10]):
        param = state_dict[key]
        print(f"  {key}: {param.shape}")
    
    # Check if there's a guide_policy in the state dict
    guide_keys = [k for k in state_dict.keys() if 'guide' in k.lower()]
    print(f"\nKeys containing 'guide': {len(guide_keys)}")
    for key in guide_keys[:5]:
        print(f"  {key}")
    
    # Check if parameters have reasonable values
    # Find a non-empty parameter
    sample_key = None
    for key in state_dict.keys():
        if state_dict[key].numel() > 0:
            sample_key = key
            break
    
    if sample_key:
        sample_param = state_dict[sample_key]
        print(f"\nSample parameter statistics ({sample_key}):")
        print(f"  Mean: {sample_param.mean().item():.6f}")
        print(f"  Std: {sample_param.std().item():.6f}")
        print(f"  Min: {sample_param.min().item():.6f}")
        print(f"  Max: {sample_param.max().item():.6f}")
    
    # Check if all parameters are zeros or NaN
    all_zero = all(torch.allclose(v, torch.zeros_like(v), atol=1e-8) for v in state_dict.values() if v.numel() > 0)
    has_nan = any(torch.isnan(v).any() for v in state_dict.values())
    has_inf = any(torch.isinf(v).any() for v in state_dict.values())
    
    print(f"\nParameter health check:")
    print(f"  All zeros: {all_zero}")
    print(f"  Has NaN: {has_nan}")
    print(f"  Has Inf: {has_inf}")
    
    if all_zero:
        print(f"\n❌ ERROR: All parameters are zero! Policy was not trained.")
        sys.exit(1)
    elif has_nan or has_inf:
        print(f"\n❌ ERROR: Parameters contain NaN or Inf! Training diverged.")
        sys.exit(1)
    else:
        print(f"\n✓ Parameters look healthy")

if 'normalizer' in ckpt:
    print(f"\n✓ Normalizer found in checkpoint")
    normalizer = ckpt['normalizer']
    print(f"  Normalizer keys: {list(normalizer.keys()) if isinstance(normalizer, dict) else type(normalizer)}")

# Now try loading stage 13
print("\n" + "="*70)
print("TESTING STAGE 13")
print("="*70)

stage13_path = "data/outputs/2025.11.06/19.20.30_train_method1_staged_unet_hybrid_square_image/policy_stage_13.pt"
print(f"\nLoading: {stage13_path}")
print(f"File size: {torch.load(stage13_path, map_location='cpu').__sizeof__() / 1e9:.2f} GB (in memory)")

ckpt13 = torch.load(stage13_path, map_location='cpu')
state_dict13 = ckpt13['state_dict']

print(f"\nStage 13 has {len(state_dict13)} parameters")

# The key question: does stage 13's state_dict contain parameters from all previous stages?
# Check if it has nested guide_policy parameters
all_keys = list(state_dict13.keys())
print(f"\nFirst 20 keys:")
for key in all_keys[:20]:
    print(f"  {key}")

# Count how many "guide_policy" levels there are
max_depth = 0
for key in all_keys:
    depth = key.count('guide_policy')
    if depth > max_depth:
        max_depth = depth

print(f"\nMax guide_policy depth: {max_depth}")
print(f"(Should be 13 if all stages are properly chained)")

if max_depth == 0:
    print(f"\n❌ ERROR: No guide_policy in state dict! Chaining is broken.")
elif max_depth < 13:
    print(f"\n⚠️ WARNING: Only {max_depth} guide policies, expected 13!")
else:
    print(f"\n✓ Guide policy chain depth looks correct")

print("="*70)


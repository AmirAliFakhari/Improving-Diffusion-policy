"""
Diagnostic script to find what's wrong with Method 1
"""
import torch
import numpy as np
import hydra
from omegaconf import OmegaConf
import os
from pathlib import Path

def load_stage_policy(checkpoint_path, device='cuda:0'):
    """Load a stage checkpoint - can be .pt or .ckpt format"""
    payload = torch.load(checkpoint_path, map_location='cpu')
    
    # Check if this is a .pt checkpoint (Method 1 format)
    if 'state_dict' in payload and 'cfg' not in payload:
        # This is a Method 1 .pt checkpoint - we need to reconstruct the policy
        # For now, just return the state dict
        print(f"  ⚠️ Found .pt checkpoint (Method 1 format)")
        print(f"  Keys in checkpoint: {list(payload.keys())}")
        return None, None
    
    # Otherwise it's a .ckpt checkpoint (baseline format)
    cfg = payload['cfg']
    
    # Create workspace and load state
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg)
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    
    policy = workspace.model
    policy.eval()
    policy.to(device)
    
    return policy, cfg

def diagnose_policy_predictions(policy, device='cuda:0'):
    """Test if policy can make basic predictions"""
    print("\n" + "="*70)
    print("TESTING BASIC POLICY PREDICTIONS")
    print("="*70)
    
    batch_size = 1
    n_obs_steps = 2
    
    # Create dummy observation
    dummy_obs = {
        'agentview_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eye_in_hand_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eef_pos': torch.randn(batch_size, n_obs_steps, 3).to(device),
        'robot0_eef_quat': torch.randn(batch_size, n_obs_steps, 4).to(device),
        'robot0_gripper_qpos': torch.randn(batch_size, n_obs_steps, 2).to(device),
    }
    
    print(f"\nInput observation shapes:")
    for key, val in dummy_obs.items():
        print(f"  {key}: {val.shape}")
    
    try:
        with torch.no_grad():
            result = policy.predict_action(dummy_obs)
        
        action = result['action']
        action_pred = result['action_pred']
        
        print(f"\n✓ Policy prediction successful!")
        print(f"  action shape: {action.shape}")
        print(f"  action_pred shape: {action_pred.shape}")
        print(f"  action range: [{action.min().item():.3f}, {action.max().item():.3f}]")
        print(f"  action mean: {action.mean().item():.3f}")
        print(f"  action std: {action.std().item():.3f}")
        
        # Check if actions are all zeros or constant
        if torch.allclose(action, torch.zeros_like(action), atol=1e-5):
            print(f"\n⚠️  WARNING: Actions are all zeros!")
            return False
        
        if action.std().item() < 1e-5:
            print(f"\n⚠️  WARNING: Actions have no variation (constant)!")
            return False
            
        return True
        
    except Exception as e:
        print(f"\n✗ Policy prediction failed with error:")
        print(f"  {e}")
        import traceback
        traceback.print_exc()
        return False

def check_guide_policy_chain(policy, stage_index):
    """Check if guide policies are properly chained"""
    print("\n" + "="*70)
    print(f"CHECKING GUIDE POLICY CHAIN FOR STAGE {stage_index}")
    print("="*70)
    
    current = policy
    depth = 0
    
    while current is not None:
        print(f"\nDepth {depth}:")
        print(f"  Stage index: {current.stage_index}")
        print(f"  Horizon: {current.horizon}")
        print(f"  Device: {next(current.model.parameters()).device}")
        print(f"  Has guide_policy: {current.guide_policy is not None}")
        
        if current.guide_policy is not None:
            guide_device = next(current.guide_policy.model.parameters()).device
            print(f"  Guide policy device: {guide_device}")
            
            if guide_device != next(current.model.parameters()).device:
                print(f"  ⚠️  WARNING: Device mismatch!")
        
        current = current.guide_policy if hasattr(current, 'guide_policy') else None
        depth += 1
        
        if depth > 20:
            print(f"\n✗ ERROR: Chain too deep (possible cycle)!")
            break
    
    expected_depth = stage_index + 1
    if depth != expected_depth:
        print(f"\n⚠️  WARNING: Expected depth {expected_depth}, got {depth}")
        return False
    else:
        print(f"\n✓ Chain depth correct: {depth}")
        return True

def compare_with_baseline(stage_policy, baseline_policy, device='cuda:0'):
    """Compare Method 1 predictions with baseline"""
    print("\n" + "="*70)
    print("COMPARING METHOD 1 vs BASELINE PREDICTIONS")
    print("="*70)
    
    batch_size = 4
    n_obs_steps = 2
    
    # Create dummy observation
    dummy_obs = {
        'agentview_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eye_in_hand_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eef_pos': torch.randn(batch_size, n_obs_steps, 3).to(device),
        'robot0_eef_quat': torch.randn(batch_size, n_obs_steps, 4).to(device),
        'robot0_gripper_qpos': torch.randn(batch_size, n_obs_steps, 2).to(device),
    }
    
    with torch.no_grad():
        method1_result = stage_policy.predict_action(dummy_obs)
        baseline_result = baseline_policy.predict_action(dummy_obs)
    
    method1_action = method1_result['action']
    baseline_action = baseline_result['action']
    
    print(f"\nMethod 1 actions:")
    print(f"  Shape: {method1_action.shape}")
    print(f"  Range: [{method1_action.min().item():.3f}, {method1_action.max().item():.3f}]")
    print(f"  Mean: {method1_action.mean().item():.3f}")
    print(f"  Std: {method1_action.std().item():.3f}")
    
    print(f"\nBaseline actions:")
    print(f"  Shape: {baseline_action.shape}")
    print(f"  Range: [{baseline_action.min().item():.3f}, {baseline_action.max().item():.3f}]")
    print(f"  Mean: {baseline_action.mean().item():.3f}")
    print(f"  Std: {baseline_action.std().item():.3f}")
    
    # Check if magnitudes are similar
    method1_mag = method1_action.abs().mean().item()
    baseline_mag = baseline_action.abs().mean().item()
    
    print(f"\nAction magnitude comparison:")
    print(f"  Method 1: {method1_mag:.3f}")
    print(f"  Baseline: {baseline_mag:.3f}")
    print(f"  Ratio: {method1_mag / (baseline_mag + 1e-8):.3f}")
    
    if method1_mag < 0.01:
        print(f"\n⚠️  WARNING: Method 1 actions are very small (near zero)!")
        return False
    
    return True

def main():
    device = 'cuda:0'
    
    # Paths
    method1_dir = Path("data/outputs/2025.11.06/19.20.30_train_method1_staged_unet_hybrid_square_image")
    baseline_ckpt = Path("data/outputs/2025.11.06/04.20.22_train_diffusion_unet_hybrid_square_image/checkpoints/epoch=0050-val_loss=0.052.ckpt")
    
    print("="*70)
    print("METHOD 1 DIAGNOSTIC TOOL")
    print("="*70)
    
    # Test Stage 13 (latest completed)
    stage = 13
    stage_ckpt = method1_dir / "checkpoints" / f"latest_stage_{stage}.ckpt"
    
    if not stage_ckpt.exists():
        print(f"\n✗ Stage {stage} checkpoint not found: {stage_ckpt}")
        return
    
    print(f"\nLoading Stage {stage} policy...")
    stage_policy, stage_cfg = load_stage_policy(str(stage_ckpt), device)
    print(f"✓ Loaded successfully")
    
    # Test 1: Basic predictions
    test1_pass = diagnose_policy_predictions(stage_policy, device)
    
    # Test 2: Guide policy chain
    test2_pass = check_guide_policy_chain(stage_policy, stage)
    
    # Test 3: Compare with baseline
    if baseline_ckpt.exists():
        print(f"\nLoading baseline policy...")
        baseline_policy, baseline_cfg = load_stage_policy(str(baseline_ckpt), device)
        print(f"✓ Loaded successfully")
        test3_pass = compare_with_baseline(stage_policy, baseline_policy, device)
    else:
        print(f"\n⚠️ Baseline checkpoint not found, skipping comparison")
        test3_pass = None
    
    # Summary
    print("\n" + "="*70)
    print("DIAGNOSTIC SUMMARY")
    print("="*70)
    print(f"Test 1 - Basic Predictions: {'✓ PASS' if test1_pass else '✗ FAIL'}")
    print(f"Test 2 - Guide Policy Chain: {'✓ PASS' if test2_pass else '✗ FAIL'}")
    if test3_pass is not None:
        print(f"Test 3 - Baseline Comparison: {'✓ PASS' if test3_pass else '✗ FAIL'}")
    print("="*70)
    
    if not test1_pass or not test2_pass:
        print("\n❌ FOUND ISSUES - See details above")
    elif test3_pass == False:
        print("\n❌ FOUND ISSUES - Method 1 predictions differ significantly from baseline")
    else:
        print("\n✓ No obvious bugs found - Issue may be algorithmic")

if __name__ == "__main__":
    main()


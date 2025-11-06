"""
Diagnostic script to check why Stage 8 might be failing
Run this if Stage 8 evaluation gets 0% success
"""
import torch
import hydra
from pathlib import Path
from omegaconf import OmegaConf
import numpy as np

def load_stage_policy(stage_idx, device='cuda:0'):
    """Load Method 1 policy with full guide chain"""
    output_dir = Path("data/outputs/2025.11.06/19.20.30_train_method1_staged_unet_hybrid_square_image")
    config_path = output_dir / ".hydra" / "config.yaml"
    
    cfg = OmegaConf.load(str(config_path))
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    
    guide_policy = None
    for s in range(stage_idx + 1):
        ckpt_path = output_dir / f"policy_stage_{s}.pt"
        ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
        
        stage_policy = hydra.utils.instantiate(
            cfg.policy,
            stage_index=s,
            guide_policy=guide_policy
        )
        
        stage_policy.load_state_dict(ckpt['state_dict'])
        if 'normalizer' in ckpt:
            stage_policy.normalizer.load_state_dict(ckpt['normalizer'])
        
        stage_policy.eval()
        guide_policy = stage_policy
    
    guide_policy = guide_policy.to(device)
    return guide_policy, cfg

def test_action_generation(policy, device='cuda:0'):
    """Test if policy can generate reasonable actions"""
    print("="*70)
    print("TEST 1: ACTION GENERATION")
    print("="*70)
    
    batch_size = 4
    n_obs_steps = 2
    
    dummy_obs = {
        'agentview_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eye_in_hand_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eef_pos': torch.randn(batch_size, n_obs_steps, 3).to(device),
        'robot0_eef_quat': torch.randn(batch_size, n_obs_steps, 4).to(device),
        'robot0_gripper_qpos': torch.randn(batch_size, n_obs_steps, 2).to(device),
    }
    
    with torch.no_grad():
        result = policy.predict_action(dummy_obs)
    
    action = result['action']
    action_pred = result.get('action_pred', None)
    
    print(f"\nAction shape: {action.shape}")
    print(f"Action range: [{action.min().item():.3f}, {action.max().item():.3f}]")
    print(f"Action mean: {action.mean().item():.3f}")
    print(f"Action std: {action.std().item():.3f}")
    
    # Check for problems
    issues = []
    
    if torch.allclose(action, torch.zeros_like(action), atol=1e-5):
        issues.append("❌ All actions are ZERO!")
    
    if action.std().item() < 1e-5:
        issues.append("❌ Actions have NO VARIATION (constant)!")
    
    if torch.isnan(action).any():
        issues.append("❌ Actions contain NaN!")
    
    if torch.isinf(action).any():
        issues.append("❌ Actions contain Inf!")
    
    if action.abs().max().item() > 100:
        issues.append(f"⚠️ Actions are VERY LARGE (max={action.abs().max().item():.3f})")
    
    if action.abs().max().item() < 0.01:
        issues.append(f"⚠️ Actions are VERY SMALL (max={action.abs().max().item():.3f})")
    
    if action_pred is not None:
        print(f"\nAction prediction shape: {action_pred.shape}")
        print(f"Action prediction range: [{action_pred.min().item():.3f}, {action_pred.max().item():.3f}]")
    
    if issues:
        print("\n⚠️ ISSUES FOUND:")
        for issue in issues:
            print(f"  {issue}")
        return False
    else:
        print("\n✓ Actions look reasonable")
        return True

def test_guide_chain(policy, device='cuda:0'):
    """Test if guide chain is properly set up"""
    print("\n" + "="*70)
    print("TEST 2: GUIDE CHAIN STRUCTURE")
    print("="*70)
    
    depth = 0
    current = policy
    stages = []
    
    while current is not None:
        stages.append(current.stage_index)
        depth += 1
        current = current.guide_policy if hasattr(current, 'guide_policy') else None
    
    print(f"\nGuide chain depth: {depth}")
    print(f"Stages: {stages}")
    
    if depth != policy.stage_index + 1:
        print(f"❌ Expected depth {policy.stage_index + 1}, got {depth}")
        return False
    
    # Check devices
    print("\nDevice check:")
    for i, stage_idx in enumerate(stages):
        stage_policy = policy
        for _ in range(len(stages) - 1 - i):
            stage_policy = stage_policy.guide_policy
        device_check = next(stage_policy.model.parameters()).device
        print(f"  Stage {stage_idx}: {device_check}")
        if device_check != torch.device(device):
            print(f"  ❌ Stage {stage_idx} on wrong device!")
            return False
    
    print("\n✓ Guide chain structure looks correct")
    return True

def test_guide_predictions(policy, device='cuda:0'):
    """Test if guide policy can make reasonable predictions"""
    print("\n" + "="*70)
    print("TEST 3: GUIDE PREDICTION QUALITY")
    print("="*70)
    
    if policy.guide_policy is None:
        print("No guide policy (Stage 0)")
        return True
    
    batch_size = 2
    n_obs_steps = 2
    
    dummy_obs = {
        'agentview_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eye_in_hand_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eef_pos': torch.randn(batch_size, n_obs_steps, 3).to(device),
        'robot0_eef_quat': torch.randn(batch_size, n_obs_steps, 4).to(device),
        'robot0_gripper_qpos': torch.randn(batch_size, n_obs_steps, 2).to(device),
    }
    
    print(f"\nTesting guide policy (Stage {policy.guide_policy.stage_index})...")
    
    with torch.no_grad():
        guide_result = policy.guide_policy.predict_action(dummy_obs)
    
    guide_action = guide_result['action']
    guide_action_pred = guide_result.get('action_pred', None)
    
    print(f"Guide action shape: {guide_action.shape}")
    print(f"Guide action range: [{guide_action.min().item():.3f}, {guide_action.max().item():.3f}]")
    print(f"Guide action std: {guide_action.std().item():.3f}")
    
    if guide_action_pred is not None:
        print(f"\nGuide action prediction shape: {guide_action_pred.shape}")
        print(f"Guide action prediction range: [{guide_action_pred.min().item():.3f}, {guide_action_pred.max().item():.3f}]")
        
        # Check if guide predicts all indices (not just its own)
        if guide_action_pred.shape[1] >= policy.stage_index:
            print(f"\n✓ Guide predicts {guide_action_pred.shape[1]} actions (needs {policy.stage_index})")
        else:
            print(f"\n❌ Guide only predicts {guide_action_pred.shape[1]} actions (needs {policy.stage_index})")
            return False
    
    if guide_action.std().item() < 1e-5:
        print("\n❌ Guide actions have no variation!")
        return False
    
    print("\n✓ Guide predictions look reasonable")
    return True

def main():
    device = 'cuda:0'
    stage = 8
    
    print("="*70)
    print(f"DIAGNOSING STAGE {stage} FAILURE")
    print("="*70)
    
    print(f"\nLoading Stage {stage} policy...")
    policy, cfg = load_stage_policy(stage, device)
    print(f"✓ Loaded successfully")
    
    # Run tests
    test1_pass = test_action_generation(policy, device)
    test2_pass = test_guide_chain(policy, device)
    test3_pass = test_guide_predictions(policy, device)
    
    # Summary
    print("\n" + "="*70)
    print("DIAGNOSTIC SUMMARY")
    print("="*70)
    print(f"Test 1 - Action Generation: {'✓ PASS' if test1_pass else '❌ FAIL'}")
    print(f"Test 2 - Guide Chain: {'✓ PASS' if test2_pass else '❌ FAIL'}")
    print(f"Test 3 - Guide Predictions: {'✓ PASS' if test3_pass else '❌ FAIL'}")
    print("="*70)
    
    if not test1_pass:
        print("\n❌ CRITICAL: Actions are not being generated correctly!")
        print("   This is an implementation bug, not a design flaw.")
    elif not test3_pass:
        print("\n❌ CRITICAL: Guide predictions are poor!")
        print("   This suggests Method 1's fundamental design is flawed.")
    else:
        print("\n✓ All basic tests pass")
        print("   If evaluation still fails, the issue is likely:")
        print("   - Closed-loop distribution shift")
        print("   - Compounding errors in cascade")
        print("   - Task-specific requirements not met")

if __name__ == "__main__":
    main()



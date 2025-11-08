"""
Phase 1: Action Output Validation
Test if Method 1 policies generate valid, non-degenerate actions
"""
import os
import torch
import numpy as np
from omegaconf import OmegaConf
import hydra

def load_policy_stage(ckpt_path, stage_index, guide_policy=None, device='cuda:0'):
    """Load a single stage policy"""
    print(f"\nLoading stage {stage_index} from {ckpt_path}")
    
    # Load config
    config_dir = os.path.dirname(os.path.dirname(ckpt_path))
    config_path = os.path.join(config_dir, '.hydra', 'config.yaml')
    cfg = OmegaConf.load(config_path)
    
    # Load checkpoint
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    print(f"  Checkpoint keys: {list(checkpoint.keys())}")
    
    # Create policy
    policy = hydra.utils.instantiate(cfg.policy, stage_index=stage_index)
    
    # Set guide if provided
    if guide_policy is not None:
        policy.guide_policy = guide_policy
        print(f"  Guide policy set: stage {guide_policy.stage_index}")
    
    # Load weights (prefer EMA)
    if 'ema_model' in checkpoint:
        print("  Loading EMA weights")
        policy.model.load_state_dict(checkpoint['ema_model'])
    else:
        print("  Loading raw weights")
        state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
        policy.load_state_dict(state_dict)
    
    # Load normalizer
    policy.set_normalizer(checkpoint['normalizer'])
    print("  Normalizer loaded")
    
    policy.to(device)
    policy.eval()
    
    return policy, cfg

def test_policy_with_random_obs(policy, cfg, device='cuda:0'):
    """Test policy with random observations"""
    print("\n" + "="*70)
    print(f"Testing Stage {policy.stage_index} with RANDOM observations")
    print("="*70)
    
    # Create random observation
    obs_shape_meta = cfg.task.shape_meta.obs
    obs_dict = {}
    
    for key, meta in obs_shape_meta.items():
        shape = meta.shape
        full_shape = [1, cfg.task.n_obs_steps] + list(shape)
        obs_dict[key] = torch.randn(full_shape, device=device)
        print(f"  {key}: {obs_dict[key].shape}")
    
    # Predict action
    print("\nPredicting action...")
    with torch.no_grad():
        try:
            result = policy.predict_action(obs_dict)
            action = result['action']
            action_pred = result['action_pred']
            
            print(f"\n✅ Prediction successful!")
            print(f"  action shape: {action.shape} (expected: [1, {cfg.task.n_action_steps}, action_dim])")
            print(f"  action_pred shape: {action_pred.shape} (expected: [1, {cfg.horizon}, action_dim])")
            
            # Statistics
            print(f"\nAction statistics:")
            print(f"  Range: [{action.min().item():.4f}, {action.max().item():.4f}]")
            print(f"  Mean: {action.mean().item():.4f}")
            print(f"  Std: {action.std().item():.4f}")
            
            # Check for issues
            issues = []
            if torch.isnan(action).any():
                issues.append("❌ Contains NaN")
            if torch.isinf(action).any():
                issues.append("❌ Contains Inf")
            if action.std().item() < 1e-6:
                issues.append("⚠️  Very low variance (degenerate)")
            if torch.abs(action).max().item() > 100:
                issues.append("⚠️  Very large magnitude")
            
            if issues:
                print("\nIssues detected:")
                for issue in issues:
                    print(f"  {issue}")
                return False
            else:
                print("\n✅ Action appears valid")
                return True
                
        except Exception as e:
            print(f"\n❌ ERROR during prediction: {e}")
            import traceback
            traceback.print_exc()
            return False

def test_policy_with_dataset_obs(policy, cfg, device='cuda:0'):
    """Test policy with real observations from dataset"""
    print("\n" + "="*70)
    print(f"Testing Stage {policy.stage_index} with DATASET observations")
    print("="*70)
    
    try:
        # Load dataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        print(f"Dataset loaded: {len(dataset)} samples")
        
        # Get a few samples
        num_samples = min(5, len(dataset))
        results = []
        
        for i in range(num_samples):
            sample = dataset[i]
            
            # Prepare observation
            obs_dict = {}
            for key in sample['obs'].keys():
                # Add batch dimension and take first n_obs_steps
                obs_data = sample['obs'][key][:cfg.task.n_obs_steps]
                obs_dict[key] = torch.from_numpy(obs_data).unsqueeze(0).to(device)
            
            # Predict
            with torch.no_grad():
                result = policy.predict_action(obs_dict)
                action = result['action']
                
                # Get ground truth
                gt_action = sample['action'][:cfg.task.n_action_steps]
                
                results.append({
                    'pred_mean': action.mean().item(),
                    'pred_std': action.std().item(),
                    'pred_range': (action.min().item(), action.max().item()),
                    'gt_mean': gt_action.mean(),
                    'gt_std': gt_action.std(),
                    'gt_range': (gt_action.min(), gt_action.max())
                })
        
        # Aggregate statistics
        print(f"\nResults from {num_samples} samples:")
        print("\nPredicted actions:")
        print(f"  Mean range: [{min(r['pred_mean'] for r in results):.4f}, {max(r['pred_mean'] for r in results):.4f}]")
        print(f"  Std range: [{min(r['pred_std'] for r in results):.4f}, {max(r['pred_std'] for r in results):.4f}]")
        
        print("\nGround truth actions:")
        print(f"  Mean range: [{min(r['gt_mean'] for r in results):.4f}, {max(r['gt_mean'] for r in results):.4f}]")
        print(f"  Std range: [{min(r['gt_std'] for r in results):.4f}, {max(r['gt_std'] for r in results):.4f}]")
        
        # Check if predicted actions are in similar range to ground truth
        pred_mag = np.mean([max(abs(r['pred_range'][0]), abs(r['pred_range'][1])) for r in results])
        gt_mag = np.mean([max(abs(r['gt_range'][0]), abs(r['gt_range'][1])) for r in results])
        
        print(f"\nAverage magnitude:")
        print(f"  Predicted: {pred_mag:.4f}")
        print(f"  Ground truth: {gt_mag:.4f}")
        print(f"  Ratio: {pred_mag/gt_mag:.2f}x")
        
        if pred_mag / gt_mag < 0.1 or pred_mag / gt_mag > 10:
            print("\n⚠️  WARNING: Predicted actions have very different magnitude than ground truth!")
            return False
        else:
            print("\n✅ Predicted actions have reasonable magnitude")
            return True
            
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("\n" + "="*70)
    print("PHASE 1: ACTION OUTPUT VALIDATION")
    print("="*70)
    
    device = torch.device('cuda:0')
    ckpt_dir = "data/outputs/2025.11.07/22.38.37_train_method1_staged_unet_hybrid_square_image"
    
    # Test Stage 0 (no guide chain)
    print("\n" + "#"*70)
    print("# TEST 1: STAGE 0 (No Guide Chain)")
    print("#"*70)
    
    stage0_ckpt = os.path.join(ckpt_dir, "policy_stage_0.pt")
    policy_stage0, cfg = load_policy_stage(stage0_ckpt, 0, guide_policy=None, device=device)
    
    stage0_random_ok = test_policy_with_random_obs(policy_stage0, cfg, device)
    stage0_dataset_ok = test_policy_with_dataset_obs(policy_stage0, cfg, device)
    
    # Test Stage 13 (full guide chain)
    print("\n" + "#"*70)
    print("# TEST 2: STAGE 13 (Full Guide Chain)")
    print("#"*70)
    
    print("\nBuilding guide chain (stages 0-12)...")
    guide_policy = None
    for stage_idx in range(13):
        ckpt_path = os.path.join(ckpt_dir, f"policy_stage_{stage_idx}.pt")
        policy, _ = load_policy_stage(ckpt_path, stage_idx, guide_policy=guide_policy, device=device)
        guide_policy = policy
    
    # Now load stage 13 with the full chain
    stage13_ckpt = os.path.join(ckpt_dir, "policy_stage_13.pt")
    policy_stage13, _ = load_policy_stage(stage13_ckpt, 13, guide_policy=guide_policy, device=device)
    
    stage13_random_ok = test_policy_with_random_obs(policy_stage13, cfg, device)
    stage13_dataset_ok = test_policy_with_dataset_obs(policy_stage13, cfg, device)
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    print("\nStage 0 (no guide):")
    print(f"  Random obs: {'✅ PASS' if stage0_random_ok else '❌ FAIL'}")
    print(f"  Dataset obs: {'✅ PASS' if stage0_dataset_ok else '❌ FAIL'}")
    
    print("\nStage 13 (full guide chain):")
    print(f"  Random obs: {'✅ PASS' if stage13_random_ok else '❌ FAIL'}")
    print(f"  Dataset obs: {'✅ PASS' if stage13_dataset_ok else '❌ FAIL'}")
    
    print("\n" + "="*70)
    print("DIAGNOSIS")
    print("="*70)
    
    if not stage0_random_ok or not stage0_dataset_ok:
        print("\n❌ CRITICAL: Stage 0 produces invalid actions")
        print("   → Issue with base policy or normalizer")
        print("   → Check normalizer statistics and model weights")
    elif not stage13_random_ok or not stage13_dataset_ok:
        print("\n❌ CRITICAL: Stage 13 produces invalid actions but Stage 0 is OK")
        print("   → Issue with guide chain accumulation")
        print("   → Long recursive chain (13 policies) may be causing degradation")
    else:
        print("\n✅ Both stages produce valid actions")
        print("   → Actions are numerically valid")
        print("   → Issue likely in environment interaction or action effectiveness")
        print("   → Next: Run actual environment evaluation on stage 0")
    
    print("="*70 + "\n")

if __name__ == '__main__':
    main()


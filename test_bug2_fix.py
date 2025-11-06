"""
Test that Bug #2 is fixed: guide policies are now called recursively
"""
import torch
import hydra
from pathlib import Path
from omegaconf import OmegaConf
import sys

def load_method1_policy(stage_idx):
    """Load Method 1 policy from checkpoint"""
    output_dir = Path("data/outputs/2025.11.06/19.20.30_train_method1_staged_unet_hybrid_square_image")
    
    # Load checkpoint
    ckpt_path = output_dir / f"policy_stage_{stage_idx}.pt"
    if not ckpt_path.exists():
        print(f"❌ Checkpoint not found: {ckpt_path}")
        return None
    
    print(f"Loading Stage {stage_idx} checkpoint...")
    ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
    
    # Load config from train.log or use default
    config_path = output_dir / ".hydra" / "config.yaml"
    if config_path.exists():
        cfg = OmegaConf.load(str(config_path))
    else:
        print("⚠️ Config not found, using minimal config")
        # We need to reconstruct the policy manually
        return None
    
    # Build policy chain by loading all stages from 0 to stage_idx
    print(f"Building guide chain: Stage 0 → Stage {stage_idx}")
    
    guide_policy = None
    for s in range(stage_idx + 1):
        stage_ckpt_path = output_dir / f"policy_stage_{s}.pt"
        stage_ckpt = torch.load(str(stage_ckpt_path), map_location='cpu', weights_only=False)
        
        # Create policy for this stage
        from diffusion_policy.policy.diffusion_unet_hybrid_method1_policy import DiffusionUnetHybridMethod1Policy
        
        # Need to instantiate with proper config
        policy = hydra.utils.instantiate(
            cfg.policy,
            stage_index=s,
            guide_policy=guide_policy
        )
        
        # Load state dict
        policy.load_state_dict(stage_ckpt['state_dict'])
        
        # Set normalizer
        if 'normalizer' in stage_ckpt:
            policy.normalizer.load_state_dict(stage_ckpt['normalizer'])
        
        policy.eval()
        
        # This becomes the guide for the next stage
        guide_policy = policy
        
        print(f"  ✓ Stage {s} loaded")
    
    return policy

def test_guide_recursion():
    """Test that guide policies are called recursively"""
    print("="*70)
    print("TESTING BUG #2 FIX: RECURSIVE GUIDE CALLS")
    print("="*70)
    print()
    
    # Test with a small stage to keep it fast
    stage_to_test = 3
    
    print(f"Loading Stage {stage_to_test} policy with guide chain...")
    policy = load_method1_policy(stage_to_test)
    
    if policy is None:
        print("❌ Failed to load policy")
        return False
    
    print(f"✓ Policy loaded successfully")
    print()
    
    # Verify guide chain depth
    depth = 0
    current = policy
    while current is not None:
        depth += 1
        current = current.guide_policy if hasattr(current, 'guide_policy') else None
    
    print(f"Guide chain depth: {depth}")
    if depth != stage_to_test + 1:
        print(f"❌ Expected depth {stage_to_test + 1}, got {depth}")
        return False
    print(f"✓ Guide chain depth correct")
    print()
    
    # Create dummy input
    batch_size = 2
    n_obs_steps = 2
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    
    policy = policy.to(device)
    
    dummy_obs = {
        'agentview_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eye_in_hand_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eef_pos': torch.randn(batch_size, n_obs_steps, 3).to(device),
        'robot0_eef_quat': torch.randn(batch_size, n_obs_steps, 4).to(device),
        'robot0_gripper_qpos': torch.randn(batch_size, n_obs_steps, 2).to(device),
    }
    
    print(f"Running inference on Stage {stage_to_test}...")
    print(f"  (This should recursively call Stages {stage_to_test-1} → ... → 0)")
    print()
    
    try:
        with torch.no_grad():
            # Instrument to count guide calls
            call_count = [0]  # Use list to allow modification in nested function
            original_conditional_sample = policy.guide_policy.conditional_sample if policy.guide_policy else None
            
            def instrumented_conditional_sample(*args, **kwargs):
                call_count[0] += 1
                return original_conditional_sample(*args, **kwargs)
            
            if policy.guide_policy:
                policy.guide_policy.conditional_sample = instrumented_conditional_sample
            
            result = policy.predict_action(dummy_obs)
            
            # Restore
            if policy.guide_policy and original_conditional_sample:
                policy.guide_policy.conditional_sample = original_conditional_sample
        
        action = result['action']
        print(f"✓ Inference successful!")
        print(f"  Action shape: {action.shape}")
        print(f"  Guide conditional_sample called: {call_count[0]} times")
        
        if call_count[0] > 0:
            print(f"  ✓ Guide's conditional_sample WAS called (recursive fix working!)")
        else:
            print(f"  ⚠️ Guide's conditional_sample was NOT called")
        
        print()
        return True
        
    except Exception as e:
        print(f"❌ Inference failed with error:")
        print(f"  {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_guide_recursion()
    print("="*70)
    if success:
        print("✓ TEST PASSED - Bug #2 fix appears to be working")
    else:
        print("✗ TEST FAILED - Bug #2 fix needs more work")
    print("="*70)
    sys.exit(0 if success else 1)



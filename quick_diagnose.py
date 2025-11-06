"""
Quick diagnostic to check what's happening with Stage 8
"""
import torch
import hydra
from pathlib import Path
from omegaconf import OmegaConf

def main():
    device = 'cuda:0'
    stage = 8
    
    print("="*70)
    print("QUICK DIAGNOSTIC: Stage 8 Action Generation")
    print("="*70)
    
    print("\n[1/4] Loading config...")
    output_dir = Path("data/outputs/2025.11.06/19.20.30_train_method1_staged_unet_hybrid_square_image")
    config_path = output_dir / ".hydra" / "config.yaml"
    
    cfg = OmegaConf.load(str(config_path))
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    print("✓ Config loaded")
    
    # Load Stage 8 policy
    print(f"\n[2/4] Loading {stage + 1} policy stages...")
    guide_policy = None
    for s in range(stage + 1):
        print(f"  Loading stage {s}...", end=" ", flush=True)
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
        print("✓")
    
    print(f"\n[3/4] Moving policy to {device}...")
    policy = guide_policy.to(device)
    print("✓ Policy loaded and moved to device")
    
    # Test action generation
    print(f"\n[4/4] Testing action generation...")
    print(f"Policy stage_index: {policy.stage_index}")
    print(f"Policy horizon: {policy.horizon}")
    print(f"Policy n_action_steps: {policy.n_action_steps}")
    print(f"Policy obs_as_global_cond: {policy.obs_as_global_cond}")
    print(f"Policy num_inference_steps: {policy.num_inference_steps}")
    
    batch_size = 2
    n_obs_steps = 2
    
    print("\nCreating dummy observations...")
    dummy_obs = {
        'agentview_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eye_in_hand_image': torch.randn(batch_size, n_obs_steps, 3, 84, 84).to(device),
        'robot0_eef_pos': torch.randn(batch_size, n_obs_steps, 3).to(device),
        'robot0_eef_quat': torch.randn(batch_size, n_obs_steps, 4).to(device),
        'robot0_gripper_qpos': torch.randn(batch_size, n_obs_steps, 2).to(device),
    }
    print("✓ Observations created")
    
    print("\nCalling predict_action (this may take a while - running diffusion loop)...")
    with torch.no_grad():
        try:
            result = policy.predict_action(dummy_obs)
            print("✓ predict_action completed!")
            action = result['action']
            action_pred = result.get('action_pred', None)
            
            print(f"\n" + "="*70)
            print("RESULTS")
            print("="*70)
            print(f"Action shape: {action.shape}")
            print(f"Action range: [{action.min().item():.3f}, {action.max().item():.3f}]")
            print(f"Action mean: {action.mean().item():.3f}")
            print(f"Action std: {action.std().item():.3f}")
            
            if action_pred is not None:
                print(f"\nAction prediction shape: {action_pred.shape}")
                print(f"Action prediction range: [{action_pred.min().item():.3f}, {action_pred.max().item():.3f}]")
            
            # Check for problems
            if torch.allclose(action, torch.zeros_like(action), atol=1e-5):
                print("\n❌ CRITICAL: All actions are ZERO!")
            elif action.std().item() < 1e-5:
                print("\n❌ CRITICAL: Actions have NO VARIATION (constant)!")
            elif torch.isnan(action).any():
                print("\n❌ CRITICAL: Actions contain NaN!")
            elif torch.isinf(action).any():
                print("\n❌ CRITICAL: Actions contain Inf!")
            else:
                print("\n✓ Actions look reasonable (not zeros, not constant, no NaN/Inf)")
                
        except Exception as e:
            print(f"\n❌ CRITICAL ERROR during action generation:")
            import traceback
            traceback.print_exc()
    
    # Check guide chain
    print("\n" + "="*70)
    print("GUIDE CHAIN STRUCTURE")
    print("="*70)
    
    depth = 0
    current = policy
    stages = []
    
    while current is not None:
        stages.append(current.stage_index)
        depth += 1
        current = current.guide_policy if hasattr(current, 'guide_policy') else None
    
    print(f"Guide chain depth: {depth}")
    print(f"Stages: {stages}")
    
    # Check if guide policies have same obs_as_global_cond
    print("\nChecking obs_as_global_cond consistency:")
    current = policy
    while current is not None:
        print(f"  Stage {current.stage_index}: obs_as_global_cond={current.obs_as_global_cond}")
        current = current.guide_policy if hasattr(current, 'guide_policy') else None

if __name__ == "__main__":
    main()


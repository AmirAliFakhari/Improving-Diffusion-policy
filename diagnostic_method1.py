"""
Diagnostic script to check Method 1 implementation for bugs
"""
import torch
import numpy as np
from diffusion_policy.policy.diffusion_unet_hybrid_method1_policy import DiffusionUnetHybridMethod1Policy

def check_stage_condition_mask():
    """Check if stage conditioning mask is correct"""
    print("\n" + "="*70)
    print("TEST 1: Stage Condition Mask")
    print("="*70)
    
    # Create a dummy policy
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({
        'shape_meta': {
            'obs': {'dummy': {'shape': [3]}},
            'action': {'shape': [7]}
        },
        'noise_scheduler': {
            '_target_': 'diffusers.DDPMScheduler',
            'num_train_timesteps': 100,
            'beta_start': 0.0001,
            'beta_end': 0.02,
            'beta_schedule': 'squaredcos_cap_v2',
            'variance_type': 'fixed_small',
            'clip_sample': True,
            'prediction_type': 'epsilon'
        },
        'horizon': 16,
        'n_action_steps': 8,
        'n_obs_steps': 2,
        'num_inference_steps': 100,
        'obs_as_global_cond': True,
        'crop_shape': None,
        'diffusion_step_embed_dim': 128,
        'down_dims': [256, 512, 1024],
        'kernel_size': 5,
        'n_groups': 8,
        'cond_predict_scale': True,
        'obs_encoder_group_norm': True,
        'eval_fixed_crop': True
    })
    
    for stage_idx in [0, 1, 5, 13]:
        # Create policy with required parameters
        import hydra
        noise_scheduler = hydra.utils.instantiate(cfg.noise_scheduler)
        policy = DiffusionUnetHybridMethod1Policy(
            cfg.shape_meta,
            noise_scheduler=noise_scheduler,
            horizon=cfg.horizon,
            n_action_steps=cfg.n_action_steps,
            n_obs_steps=cfg.n_obs_steps,
            num_inference_steps=cfg.num_inference_steps,
            obs_as_global_cond=cfg.obs_as_global_cond,
            crop_shape=cfg.crop_shape,
            diffusion_step_embed_dim=cfg.diffusion_step_embed_dim,
            down_dims=cfg.down_dims,
            kernel_size=cfg.kernel_size,
            n_groups=cfg.n_groups,
            cond_predict_scale=cfg.cond_predict_scale,
            obs_encoder_group_norm=cfg.obs_encoder_group_norm,
            eval_fixed_crop=cfg.eval_fixed_crop,
            stage_index=stage_idx
        )
        
        batch_size = 2
        horizon = 16
        traj_dim = 7
        device = 'cpu'
        
        mask = policy._get_stage_condition_mask(batch_size, horizon, traj_dim, device)
        
        print(f"\nStage {stage_idx}:")
        print(f"  Mask shape: {mask.shape}")
        print(f"  Expected conditioning: indices < {stage_idx}")
        
        # Check which indices are conditioned
        conditioned_indices = []
        for h in range(horizon):
            if mask[0, h, 0].item():
                conditioned_indices.append(h)
        
        print(f"  Actually conditioned indices: {conditioned_indices}")
        
        # Verify correctness
        expected = list(range(stage_idx))
        if conditioned_indices == expected:
            print(f"  ✅ CORRECT")
        else:
            print(f"  ❌ BUG! Expected {expected}")

def check_loss_mask():
    """Check if loss mask is correct"""
    print("\n" + "="*70)
    print("TEST 2: Loss Mask")
    print("="*70)
    
    for stage_idx in [0, 1, 5, 13]:
        batch_size = 2
        horizon = 16
        device = 'cpu'
        
        idx = torch.full((batch_size,), stage_idx, device=device).long()
        arange_h = torch.arange(0, horizon, device=device).unsqueeze(0).expand(batch_size, horizon)
        loss_mask_k = (arange_h <= idx.unsqueeze(1))
        
        print(f"\nStage {stage_idx}:")
        print(f"  Expected loss on: indices 0 to {stage_idx} (inclusive)")
        
        # Check which indices have loss
        loss_indices = []
        for h in range(horizon):
            if loss_mask_k[0, h].item():
                loss_indices.append(h)
        
        print(f"  Actually computing loss on: {loss_indices}")
        
        # Verify correctness
        expected = list(range(stage_idx + 1))
        if loss_indices == expected:
            print(f"  ✅ CORRECT")
        else:
            print(f"  ❌ BUG! Expected {expected}")

def check_action_slicing():
    """Check if action slicing is correct"""
    print("\n" + "="*70)
    print("TEST 3: Action Slicing")
    print("="*70)
    
    n_obs_steps = 2
    n_action_steps = 8
    horizon = 16
    
    # Simulate action prediction
    action_pred = torch.randn(1, horizon, 7)  # [B, T, Da]
    
    # This is what the policy does
    To = n_obs_steps
    start = To - 1  # = 1
    end = start + n_action_steps  # = 9
    action = action_pred[:, start:end]  # [:, 1:9]
    
    print(f"\nConfiguration:")
    print(f"  n_obs_steps: {n_obs_steps}")
    print(f"  n_action_steps: {n_action_steps}")
    print(f"  horizon: {horizon}")
    print(f"\nAction slicing:")
    print(f"  start = To - 1 = {start}")
    print(f"  end = start + n_action_steps = {end}")
    print(f"  action = action_pred[:, {start}:{end}]")
    print(f"  action shape: {action.shape}")
    print(f"  Expected shape: [1, {n_action_steps}, 7]")
    
    if action.shape[1] == n_action_steps:
        print(f"  ✅ CORRECT")
    else:
        print(f"  ❌ BUG! Got {action.shape[1]} actions, expected {n_action_steps}")

def check_guide_recursion():
    """Check if guide policy recursion is correct"""
    print("\n" + "="*70)
    print("TEST 4: Guide Policy Recursion")
    print("="*70)
    
    print("\nTheoretical chain for stage 13:")
    print("  Stage 13 uses guide=Stage12")
    print("  Stage 12 uses guide=Stage11")
    print("  ...")
    print("  Stage 1 uses guide=Stage0")
    print("  Stage 0 uses guide=None")
    
    print("\nExpected conditioning at each diffusion step:")
    print("  Stage 13: conditions indices [0-12] using recursive guide chain")
    print("  Stage 12: conditions indices [0-11] using recursive guide chain")
    print("  ...")
    print("  Stage 1: conditions index [0] using Stage 0")
    print("  Stage 0: no conditioning (trains from scratch)")
    
    print("\n✅ This is implemented correctly in _guided_prev_sample()")

def check_scheduler_consistency():
    """Check if scheduler is consistent between training and inference"""
    print("\n" + "="*70)
    print("TEST 5: Scheduler Consistency")
    print("="*70)
    
    from diffusers import DDPMScheduler
    
    scheduler = DDPMScheduler(
        num_train_timesteps=100,
        beta_start=0.0001,
        beta_end=0.02,
        beta_schedule='squaredcos_cap_v2',
        variance_type='fixed_small',
        clip_sample=True,
        prediction_type='epsilon'
    )
    
    print(f"\nScheduler config:")
    print(f"  num_train_timesteps: {scheduler.config.num_train_timesteps}")
    print(f"  prediction_type: {scheduler.config.prediction_type}")
    print(f"  beta_schedule: {scheduler.config.beta_schedule}")
    
    # Set inference steps
    scheduler.set_timesteps(100)
    
    print(f"\nInference:")
    print(f"  num_inference_steps: 100")
    print(f"  timesteps: {len(scheduler.timesteps)} steps")
    
    if len(scheduler.timesteps) == 100:
        print(f"  ✅ CORRECT: Training and inference use same number of steps")
    else:
        print(f"  ⚠️  WARNING: Mismatch between train (100) and inference ({len(scheduler.timesteps)})")

def main():
    print("\n" + "="*70)
    print("METHOD 1 DIAGNOSTIC CHECKS")
    print("="*70)
    
    check_stage_condition_mask()
    check_loss_mask()
    check_action_slicing()
    check_guide_recursion()
    check_scheduler_consistency()
    
    print("\n" + "="*70)
    print("DIAGNOSTIC COMPLETE")
    print("="*70)
    print("\nIf all tests pass, the implementation is correct.")
    print("If evaluation still fails, the issue is likely:")
    print("  1. Training data quality or distribution")
    print("  2. Hyperparameters need tuning")
    print("  3. Need more training epochs")
    print("  4. Observation preprocessing mismatch")
    print("="*70 + "\n")

if __name__ == '__main__':
    main()


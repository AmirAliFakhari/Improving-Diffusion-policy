"""
Test if stage 0 policy works in isolation
"""
import os
import hydra
from omegaconf import OmegaConf
import torch
import numpy as np
import json

def test_stage0():
    print("\n" + "="*70)
    print("TESTING STAGE 0 IN ISOLATION")
    print("="*70)
    
    # Load config
    config_path = "data/outputs/2025.11.07/22.38.37_train_method1_staged_unet_hybrid_square_image/.hydra/config.yaml"
    cfg = OmegaConf.load(config_path)
    
    # Load checkpoint
    ckpt_path = "data/outputs/2025.11.07/22.38.37_train_method1_staged_unet_hybrid_square_image/policy_stage_0.pt"
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    
    print(f"\nCheckpoint keys: {list(checkpoint.keys())}")
    print(f"Using EMA: {'ema_model' in checkpoint}")
    
    # Create policy
    policy = hydra.utils.instantiate(cfg.policy, stage_index=0)
    
    # Load weights
    if 'ema_model' in checkpoint:
        print("Loading EMA weights...")
        policy.model.load_state_dict(checkpoint['ema_model'])
    else:
        print("Loading raw weights...")
        state_dict = checkpoint.get('model', checkpoint)
        policy.load_state_dict(state_dict)
    
    # Load normalizer
    policy.set_normalizer(checkpoint['normalizer'])
    
    device = torch.device('cuda:0')
    policy.to(device)
    policy.eval()
    
    print(f"\nPolicy loaded on {device}")
    print(f"Stage index: {policy.stage_index}")
    print(f"Guide policy: {policy._guide_policy}")
    
    # Create a dummy observation
    print("\n" + "-"*70)
    print("Testing with dummy observation...")
    print("-"*70)
    
    # Get observation shape from config
    obs_shape_meta = cfg.task.shape_meta.obs
    
    # Create dummy obs dict
    obs_dict = {}
    for key, meta in obs_shape_meta.items():
        shape = meta.shape
        # Add batch and temporal dimensions
        full_shape = [1, cfg.task.n_obs_steps] + list(shape)
        obs_dict[key] = torch.randn(full_shape, device=device)
        print(f"  {key}: {obs_dict[key].shape}")
    
    # Predict action
    print("\nPredicting action...")
    with torch.no_grad():
        try:
            result = policy.predict_action(obs_dict)
            action = result['action']
            print(f"✅ Action shape: {action.shape}")
            print(f"✅ Action range: [{action.min().item():.3f}, {action.max().item():.3f}]")
            print(f"✅ Action mean: {action.mean().item():.3f}")
            print(f"✅ Action std: {action.std().item():.3f}")
            
            # Check for NaN/Inf
            if torch.isnan(action).any():
                print("❌ ACTION CONTAINS NaN!")
                return False
            if torch.isinf(action).any():
                print("❌ ACTION CONTAINS Inf!")
                return False
            
            print("✅ Action is finite and valid")
            return True
            
        except Exception as e:
            print(f"❌ ERROR during prediction: {e}")
            import traceback
            traceback.print_exc()
            return False

def test_full_chain():
    print("\n" + "="*70)
    print("TESTING FULL CHAIN (STAGE 13)")
    print("="*70)
    
    # This would be the eval_method1.py logic
    print("\nLoading stage 13 with full guide chain...")
    print("(This is what eval_method1.py does)")
    
    config_path = "data/outputs/2025.11.07/22.38.37_train_method1_staged_unet_hybrid_square_image/.hydra/config.yaml"
    cfg = OmegaConf.load(config_path)
    
    ckpt_dir = "data/outputs/2025.11.07/22.38.37_train_method1_staged_unet_hybrid_square_image"
    device = torch.device('cuda:0')
    
    guide_policy = None
    
    for stage_idx in range(14):  # 0 to 13
        print(f"\nLoading stage {stage_idx}...")
        
        ckpt_path = os.path.join(ckpt_dir, f'policy_stage_{stage_idx}.pt')
        if not os.path.exists(ckpt_path):
            print(f"❌ Missing checkpoint: {ckpt_path}")
            return False
        
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        
        # Create policy
        stage_policy = hydra.utils.instantiate(cfg.policy, stage_index=stage_idx)
        
        # Set guide
        if guide_policy is not None:
            stage_policy.guide_policy = guide_policy
            print(f"  Set guide policy: stage {guide_policy.stage_index}")
        
        # Load weights (prefer EMA)
        if 'ema_model' in checkpoint:
            stage_policy.model.load_state_dict(checkpoint['ema_model'])
        else:
            state_dict = checkpoint.get('model', checkpoint)
            stage_policy.load_state_dict(state_dict)
        
        # Load normalizer
        stage_policy.set_normalizer(checkpoint['normalizer'])
        
        stage_policy.to(device)
        stage_policy.eval()
        
        guide_policy = stage_policy
    
    print("\n✅ Full chain loaded (stages 0-13)")
    
    # Test with dummy observation
    print("\n" + "-"*70)
    print("Testing full chain with dummy observation...")
    print("-"*70)
    
    obs_shape_meta = cfg.task.shape_meta.obs
    obs_dict = {}
    for key, meta in obs_shape_meta.items():
        shape = meta.shape
        full_shape = [1, cfg.task.n_obs_steps] + list(shape)
        obs_dict[key] = torch.randn(full_shape, device=device)
        print(f"  {key}: {obs_dict[key].shape}")
    
    print("\nPredicting action with full chain...")
    with torch.no_grad():
        try:
            result = guide_policy.predict_action(obs_dict)
            action = result['action']
            print(f"✅ Action shape: {action.shape}")
            print(f"✅ Action range: [{action.min().item():.3f}, {action.max().item():.3f}]")
            print(f"✅ Action mean: {action.mean().item():.3f}")
            print(f"✅ Action std: {action.std().item():.3f}")
            
            if torch.isnan(action).any():
                print("❌ ACTION CONTAINS NaN!")
                return False
            if torch.isinf(action).any():
                print("❌ ACTION CONTAINS Inf!")
                return False
            
            print("✅ Action is finite and valid")
            return True
            
        except Exception as e:
            print(f"❌ ERROR during prediction: {e}")
            import traceback
            traceback.print_exc()
            return False

if __name__ == '__main__':
    stage0_ok = test_stage0()
    full_chain_ok = test_full_chain()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Stage 0 alone: {'✅ PASS' if stage0_ok else '❌ FAIL'}")
    print(f"Full chain (stage 13): {'✅ PASS' if full_chain_ok else '❌ FAIL'}")
    
    if not stage0_ok:
        print("\n❌ Even stage 0 fails - fundamental issue with policy or normalizer")
    elif not full_chain_ok:
        print("\n❌ Stage 0 works but full chain fails - issue with guide chaining")
    else:
        print("\n✅ Both work - issue must be with environment interaction")
        print("\nPossible causes:")
        print("  1. Observation preprocessing in environment doesn't match training")
        print("  2. Action space mismatch (abs_action setting)")
        print("  3. Normalizer trained on different data distribution")
        print("  4. Policy outputs reasonable actions but they're not effective")
    print("="*70 + "\n")


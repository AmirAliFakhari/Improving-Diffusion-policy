"""
Simple diagnostic script to check Method 1 core logic
"""
import torch

def check_stage_condition_mask():
    """Check if stage conditioning mask is correct"""
    print("\n" + "="*70)
    print("TEST 1: Stage Condition Mask (Conditioning)")
    print("="*70)
    
    for stage_idx in [0, 1, 5, 13]:
        batch_size = 2
        horizon = 16
        traj_dim = 7
        device = 'cpu'
        
        # This is the actual code from the policy
        if stage_idx <= 0:
            mask = torch.zeros((batch_size, horizon, traj_dim), dtype=torch.bool, device=device)
        else:
            idx = torch.full((batch_size,), stage_idx, device=device).long()
            arange_h = torch.arange(0, horizon, device=device).unsqueeze(0).expand(batch_size, horizon)
            mask = (arange_h < idx.unsqueeze(1)).unsqueeze(-1).expand(batch_size, horizon, traj_dim)
        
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
    print("TEST 2: Loss Mask (Training)")
    print("="*70)
    
    for stage_idx in [0, 1, 5, 13]:
        batch_size = 2
        horizon = 16
        device = 'cpu'
        
        # This is the actual code from compute_loss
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
    
    print(f"\nAction indices used:")
    print(f"  Indices {start} to {end-1} (inclusive)")
    print(f"  This corresponds to timesteps after observation window")

def check_consistency():
    """Check consistency between conditioning and loss masks"""
    print("\n" + "="*70)
    print("TEST 4: Conditioning vs Loss Consistency")
    print("="*70)
    
    for stage_idx in [1, 5, 13]:
        batch_size = 1
        horizon = 16
        device = 'cpu'
        
        # Conditioning mask (indices < stage_idx)
        idx_cond = torch.full((batch_size,), stage_idx, device=device).long()
        arange_h = torch.arange(0, horizon, device=device).unsqueeze(0).expand(batch_size, horizon)
        cond_mask = (arange_h < idx_cond.unsqueeze(1))
        
        # Loss mask (indices <= stage_idx)
        idx_loss = torch.full((batch_size,), stage_idx, device=device).long()
        loss_mask = (arange_h <= idx_loss.unsqueeze(1))
        
        conditioned = [h for h in range(horizon) if cond_mask[0, h].item()]
        trained = [h for h in range(horizon) if loss_mask[0, h].item()]
        
        print(f"\nStage {stage_idx}:")
        print(f"  Conditioned (from guide): {conditioned}")
        print(f"  Trained (compute loss): {trained}")
        print(f"  Trained but not conditioned: {[h for h in trained if h not in conditioned]}")
        
        # The key insight: stage K trains on index K (not conditioned)
        # and also trains on indices 0 to K-1 (which ARE conditioned by guide)
        if trained == list(range(stage_idx + 1)) and conditioned == list(range(stage_idx)):
            print(f"  ✅ CORRECT: Stage {stage_idx} trains on index {stage_idx} + earlier indices")
        else:
            print(f"  ❌ BUG!")

def main():
    print("\n" + "="*70)
    print("METHOD 1 DIAGNOSTIC CHECKS")
    print("="*70)
    
    check_stage_condition_mask()
    check_loss_mask()
    check_action_slicing()
    check_consistency()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("\nKey Implementation Details:")
    print("  1. Stage K conditions indices [0, K-1] using guide policies")
    print("  2. Stage K computes loss on indices [0, K] (including K itself)")
    print("  3. Actions are sliced from indices [To-1 : To-1+n_action_steps]")
    print("  4. Guide policies are called recursively at each diffusion step")
    
    print("\nIf all tests pass ✅, the core logic is correct!")
    print("="*70 + "\n")

if __name__ == '__main__':
    main()



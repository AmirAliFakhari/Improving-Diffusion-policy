"""
Evaluation script for Method 1 (staged training)
Usage:
python eval_method1.py --checkpoint data/outputs/2025.10.31/18.13.53_train_method1_staged_unet_hybrid_square_image/policy_stage_2.pt -o eval_method1_output
"""

import sys
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import os
import pathlib
import click
import hydra
import torch
import json
from omegaconf import OmegaConf
from diffusion_policy.policy.diffusion_unet_hybrid_method1_policy import DiffusionUnetHybridMethod1Policy

# Register eval resolver for OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)

def move_policy_to_device(policy, device_obj):
    """
    Recursively move policy and all nested guide_policies to device.
    Since guide_policy is stored as an attribute (not a submodule),
    it won't be automatically moved by .to(device)
    """
    policy.to(device_obj)
    policy.eval()
    
    # Recursively move guide_policy if it exists
    if hasattr(policy, 'guide_policy') and policy.guide_policy is not None:
        move_policy_to_device(policy.guide_policy, device_obj)

@click.command()
@click.option('-c', '--checkpoint', required=True, help='Path to policy_stage_X.pt checkpoint')
@click.option('-o', '--output_dir', required=True, help='Output directory for evaluation results')
@click.option('-d', '--device', default='cuda:0', help='Device to run on')
@click.option('--config_dir', default=None, help='Config directory (auto-detect from checkpoint path if not provided)')
def main(checkpoint, output_dir, device, config_dir):
    """
    Evaluate Method 1 trained policy
    
    IMPORTANT: Method 1 uses staged training. For proper evaluation, we need to:
    1. Load all stages (0, 1, 2) 
    2. Chain them together with guide policies
    3. Use the final stage (stage 2) with previous stages as guides
    """
    if os.path.exists(output_dir):
        click.confirm(f"Output path {output_dir} already exists! Overwrite?", abort=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Auto-detect config directory if not provided
    if config_dir is None:
        ckpt_dir = os.path.dirname(os.path.abspath(checkpoint))
        config_dir = os.path.join(ckpt_dir, '.hydra')
    
    # Load config
    config_path = os.path.join(config_dir, 'config.yaml')
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found at {config_path}")
    
    print(f"Loading config from {config_path}")
    cfg = OmegaConf.load(config_path)
    
    # Determine stage index from checkpoint filename
    import re
    match = re.search(r'stage_(\d+)', checkpoint)
    if match:
        final_stage_index = int(match.group(1))
        print(f"Detected final stage index: {final_stage_index}")
    else:
        final_stage_index = 2
        print(f"Could not detect stage index, using default: {final_stage_index}")
    
    # Get checkpoint directory
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint))
    
    # Load all stages and chain them together
    print("\n" + "="*70)
    print("Loading Method 1 stages for proper evaluation")
    print("="*70)
    
    guide_policy = None
    
    # Load stages in order: 0 -> 1 -> 2
    for stage_idx in range(final_stage_index + 1):
        stage_ckpt_path = os.path.join(ckpt_dir, f'policy_stage_{stage_idx}.pt')
        
        if not os.path.exists(stage_ckpt_path):
            print(f"⚠️  Warning: Stage {stage_idx} checkpoint not found at {stage_ckpt_path}")
            if stage_idx < final_stage_index:
                print(f"⚠️  Cannot load guide policy for stage {stage_idx + 1}. Evaluation may fail.")
            continue
        
        print(f"\nLoading stage {stage_idx} from {stage_ckpt_path}")
        stage_ckpt = torch.load(stage_ckpt_path, map_location='cpu')
        
        # Create policy for this stage
        stage_policy = hydra.utils.instantiate(
            cfg.policy,
            stage_index=stage_idx,
            guide_policy=guide_policy  # Use previous stage as guide
        )
        
        # Load weights (prefer EMA model weights if available)
        missing_keys, unexpected_keys = stage_policy.load_state_dict(
            stage_ckpt['state_dict'], strict=False
        )
        if 'ema_model' in stage_ckpt:
            try:
                stage_policy.model.load_state_dict(stage_ckpt['ema_model'], strict=False)
                print(f"  Loaded EMA weights for stage model (overrode model params)")
            except Exception as e:
                print(f"  Warning: Failed to load EMA weights, using raw weights. Error: {e}")
        print(f"  Loaded weights (ignored {len(unexpected_keys)} keys)")
        
        # Load normalizer
        if 'normalizer' in stage_ckpt:
            from diffusion_policy.model.common.normalizer import LinearNormalizer
            normalizer = LinearNormalizer()
            normalizer.load_state_dict(stage_ckpt['normalizer'])
            stage_policy.set_normalizer(normalizer)
            print(f"  Loaded normalizer")
        
        # Move to device and set to eval mode (recursively moves guide_policies too)
        device_obj = torch.device(device)
        move_policy_to_device(stage_policy, device_obj)
        
        # Use this stage as guide for next stage
        guide_policy = stage_policy
        print(f"  Stage {stage_idx} loaded and ready")
    
    # Final policy is the last stage with all previous stages as guides
    if guide_policy is None:
        raise RuntimeError(f"Failed to load any stages! Check that checkpoints exist in {ckpt_dir}")
    
    policy = guide_policy
    print(f"\n✅ Final policy (stage {final_stage_index}) loaded with guide policies")
    print(f"Policy loaded on {device}")
    
    # Create env runner
    print("\nCreating environment runner...")
    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=output_dir)
    
    # Run evaluation
    print("Running evaluation...")
    with torch.no_grad():
        runner_log = env_runner.run(policy)
    
    # Print results
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    for key, value in runner_log.items():
        if isinstance(value, (int, float)):
            print(f"{key}: {value}")
    
    # Save results to JSON
    json_log = dict()
    for key, value in runner_log.items():
        if isinstance(value, (int, float, str, list, dict)):
            json_log[key] = value
        else:
            json_log[key] = str(value)
    
    out_path = os.path.join(output_dir, 'eval_log.json')
    with open(out_path, 'w') as f:
        json.dump(json_log, f, indent=2, sort_keys=True)
    print(f"\nResults saved to {out_path}")

if __name__ == '__main__':
    main()

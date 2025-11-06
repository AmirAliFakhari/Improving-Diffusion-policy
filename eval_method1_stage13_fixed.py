"""
Evaluate Method 1 Stage 13 with the Bug #2 fix applied
This loads the trained Stage 13 checkpoint and runs it with the new recursive guide logic
"""
import sys
import os
import pathlib
import click
import hydra
import torch
import dill
from omegaconf import OmegaConf

# Register eval resolver for OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)

def move_policy_to_device(policy, device_obj):
    """
    Recursively move policy and all nested guide_policies to device.
    """
    policy.to(device_obj)
    policy.eval()
    
    # Recursively move guide_policy if it exists
    if hasattr(policy, 'guide_policy') and policy.guide_policy is not None:
        move_policy_to_device(policy.guide_policy, device_obj)

@click.command()
@click.option('-s', '--stage', default=13, type=int, help='Stage index to evaluate')
@click.option('-o', '--output', default='eval_stage13_fixed_output', help='Output directory')
@click.option('-d', '--device', default='cuda:0', help='Device to use')
def main(stage, output, device):
    # Output path
    output_path = pathlib.Path(output)
    if output_path.exists():
        click.confirm(f'Output path {output_path} already exists! Overwrite?', abort=True)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load config
    config_dir = pathlib.Path("data/outputs/2025.11.06/19.20.30_train_method1_staged_unet_hybrid_square_image")
    config_path = config_dir / ".hydra" / "config.yaml"
    
    if not config_path.exists():
        print(f"❌ Config not found: {config_path}")
        print("   Cannot reconstruct policy without config")
        return
    
    cfg = OmegaConf.load(str(config_path))
    # Don't resolve - some interpolations may not be available
    # OmegaConf.resolve(cfg)
    
    print("="*70)
    print(f"Evaluating Method 1 Stage {stage} with Bug #2 Fix")
    print("="*70)
    print(f"Stage: {stage}")
    print(f"Output directory: {output}")
    print(f"Device: {device}")
    print("="*70)
    print()
    
    # Build the full guide chain
    print(f"Building policy chain from Stage 0 to Stage {stage}...")
    
    guide_policy = None
    for s in range(stage + 1):
        ckpt_path = config_dir / f"policy_stage_{s}.pt"
        
        if not ckpt_path.exists():
            print(f"❌ Checkpoint not found: {ckpt_path}")
            return
        
        print(f"  Loading Stage {s}...", end='', flush=True)
        
        # Load checkpoint
        ckpt = torch.load(str(ckpt_path), map_location='cpu', weights_only=False)
        
        # Create policy for this stage
        stage_policy = hydra.utils.instantiate(
            cfg.policy,
            stage_index=s,
            guide_policy=guide_policy
        )
        
        # Load weights
        stage_policy.load_state_dict(ckpt['state_dict'])
        
        # Set normalizer
        if 'normalizer' in ckpt:
            stage_policy.normalizer.load_state_dict(ckpt['normalizer'])
        
        print(f" ✓")
        
        # This becomes the guide for next stage
        guide_policy = stage_policy
    
    # Now move the entire chain to device recursively
    print()
    print(f"Moving policy chain to device {device}...")
    move_policy_to_device(guide_policy, device)
    
    policy = guide_policy  # Final policy is Stage s
    
    print()
    print(f"✓ Policy chain built successfully!")
    print(f"  Final stage: {policy.stage_index}")
    
    # Verify guide chain
    depth = 0
    current = policy
    while current is not None:
        depth += 1
        current = current.guide_policy if hasattr(current, 'guide_policy') else None
    print(f"  Guide chain depth: {depth} (expected {stage + 1})")
    
    if depth != stage + 1:
        print(f"  ⚠️ Warning: Depth mismatch!")
    
    print()
    
    # Setup environment runner
    print("Setting up environment runner...")
    env_runner = hydra.utils.instantiate(
        cfg.task.env_runner,
        output_dir=str(output_path)
    )
    print("✓ Environment runner ready")
    print()
    
    # Run evaluation
    print("="*70)
    print("RUNNING EVALUATION")
    print("="*70)
    print(f"Note: With the Bug #2 fix, the guide chain will be used recursively")
    print(f"      Stage {stage} → Stage {stage-1} → ... → Stage 0")
    print()
    
    policy.eval()
    runner_log = env_runner.run(policy)
    
    # Print results
    print()
    print("="*70)
    print("RESULTS")
    print("="*70)
    for key, value in runner_log.items():
        if not key.startswith('sim_video'):
            print(f"{key}: {value}")
    
    # Save results
    import json
    eval_log_path = output_path / 'eval_log.json'
    
    # Filter out video objects for JSON serialization
    eval_log_dict = {}
    for key, value in runner_log.items():
        try:
            import wandb
            if isinstance(value, wandb.sdk.data_types.video.Video):
                eval_log_dict[key] = value._path
            else:
                eval_log_dict[key] = value
        except (ImportError, AttributeError):
            # Skip values that can't be serialized
            try:
                json.dumps(value)
                eval_log_dict[key] = value
            except:
                pass
    
    json.dump(eval_log_dict, open(str(eval_log_path), 'w'), indent=2, sort_keys=True)
    
    print()
    print("="*70)
    print(f"Evaluation complete! Results saved to: {eval_log_path}")
    print("="*70)

if __name__ == '__main__':
    main()


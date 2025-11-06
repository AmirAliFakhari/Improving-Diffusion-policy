"""
Simple evaluation script for Method 1 (staged training) - No parallel envs
Usage:
python eval_method1_simple.py --checkpoint data/outputs/.../policy_stage_2.pt -o eval_output --n_test 10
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
import numpy as np
from tqdm import tqdm

# Register eval resolver for OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)

@click.command()
@click.option('-c', '--checkpoint', required=True, help='Path to policy_stage_X.pt checkpoint')
@click.option('-o', '--output_dir', required=True, help='Output directory for evaluation results')
@click.option('-d', '--device', default='cuda:0', help='Device to run on')
@click.option('--n_test', default=50, help='Number of test episodes')
@click.option('--config_dir', default=None, help='Config directory (auto-detect if not provided)')
def main(checkpoint, output_dir, device, n_test, config_dir):
    """
    Evaluate Method 1 trained policy with simple single-env approach
    """
    if os.path.exists(output_dir):
        click.confirm(f"Output path {output_dir} already exists! Overwrite?", abort=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint}")
    ckpt = torch.load(checkpoint, map_location='cpu')
    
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
    
    # Determine stage index
    import re
    match = re.search(r'stage_(\d+)', checkpoint)
    stage_index = int(match.group(1)) if match else 2
    print(f"Stage index: {stage_index}")
    
    # Create policy
    print("Creating policy...")
    # For Method 1, the model was trained with a specific horizon
    # The model output shape suggests it expects horizon=4, but config says horizon=3
    # Use the config horizon, but if there's a mismatch, we'll need to adjust
    policy = hydra.utils.instantiate(
        cfg.policy,
        stage_index=stage_index,
        guide_policy=None
    )
    # Override horizon if needed - check if model expects different horizon
    # The model was trained with horizon=3 (3 stages), but the actual trajectory length might be different
    # For now, use the config horizon
    
    # Load weights
    print("Loading weights...")
    missing_keys, unexpected_keys = policy.load_state_dict(ckpt['state_dict'], strict=False)
    print(f"Loaded weights (ignored {len(unexpected_keys)} keys)")
    
    # Load normalizer
    if 'normalizer' in ckpt:
        from diffusion_policy.model.common.normalizer import LinearNormalizer
        normalizer = LinearNormalizer()
        normalizer.load_state_dict(ckpt['normalizer'])
        policy.set_normalizer(normalizer)
        print("Loaded normalizer")
    
    # Move to device
    device = torch.device(device)
    policy.to(device)
    policy.eval()
    print(f"Policy loaded on {device}")
    
    # Create single environment
    print("Creating test environment...")
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    
    env_meta = FileUtils.get_env_metadata_from_dataset(cfg.task.dataset_path)
    # Initialize observation modality mapping for images
    import collections
    import robomimic.utils.obs_utils as ObsUtils
    modality_mapping = collections.defaultdict(list)
    for key, attr in cfg.task.shape_meta['obs'].items():
        modality_mapping[attr.get('type', 'low_dim')].append(key)
    ObsUtils.initialize_obs_modality_mapping_from_dict(modality_mapping)
    
    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False,
        render_offscreen=True,
        use_image_obs=True
    )
    
    # Run evaluation
    print(f"\nRunning evaluation on {n_test} episodes...")
    results = []
    successes = []
    rewards_list = []
    
    n_obs_steps = cfg.n_obs_steps
    n_action_steps = cfg.n_action_steps
    
    with torch.no_grad():
        for episode_idx in tqdm(range(n_test), desc="Evaluating"):
            # Reset
            env.reset()
            obs = env.get_observation()
            
            # Initialize obs history
            obs_history = []
            episode_reward = 0
            step_count = 0
            max_steps = 400
            
            done = False
            while not done and step_count < max_steps:
                # Build observation dict
                obs_dict = {}
                obs_history.append(obs)
                
                # Keep only last n_obs_steps
                if len(obs_history) > n_obs_steps:
                    obs_history = obs_history[-n_obs_steps:]
                
                # Pad if needed
                while len(obs_history) < n_obs_steps:
                    obs_history.insert(0, obs_history[0])
                
                # Stack observations
                for key in obs.keys():
                    if key in ['agentview_image', 'robot0_eye_in_hand_image']:
                        # Images: stack along time dimension
                        obs_dict[key] = np.stack([o[key] for o in obs_history], axis=0)
                    else:
                        # Low-dim: stack
                        obs_dict[key] = np.stack([o[key] for o in obs_history], axis=0)
                
                # Convert to torch and add batch dim
                obs_dict_torch = {}
                for key, value in obs_dict.items():
                    # Convert to float32 and ensure correct shape
                    if value.dtype == np.float64:
                        value = value.astype(np.float32)
                    obs_dict_torch[key] = torch.from_numpy(value).unsqueeze(0).to(device)
                
                # Predict action
                result = policy.predict_action(obs_dict_torch)
                action = result['action'][0].cpu().numpy()  # Remove batch dim
                
                # Execute actions
                for i in range(min(n_action_steps, action.shape[0])):
                    if done or step_count >= max_steps:
                        break
                    obs, reward, done, info = env.step(action[i])
                    episode_reward += reward
                    step_count += 1
            
            # Record results
            success = int(info.get('success', 0))
            successes.append(success)
            rewards_list.append(episode_reward)
            results.append({
                'episode': episode_idx,
                'success': success,
                'reward': episode_reward,
                'steps': step_count
            })
    
    # Close environment
    env.close()
    
    # Compute statistics
    success_rate = np.mean(successes)
    mean_reward = np.mean(rewards_list)
    
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"Episodes: {n_test}")
    print(f"Success Rate: {success_rate:.1%} ({sum(successes)}/{n_test})")
    print(f"Mean Reward: {mean_reward:.2f}")
    print(f"Checkpoint: {checkpoint}")
    print("="*70)
    
    # Save results
    summary = {
        'checkpoint': checkpoint,
        'n_episodes': n_test,
        'success_rate': success_rate,
        'mean_reward': mean_reward,
        'num_successes': int(sum(successes)),
        'results_per_episode': results
    }
    
    out_path = os.path.join(output_dir, 'eval_results.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nResults saved to {out_path}")

if __name__ == '__main__':
    main()





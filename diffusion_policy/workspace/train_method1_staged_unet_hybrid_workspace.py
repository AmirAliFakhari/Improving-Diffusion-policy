import os
import copy
import json
import tqdm
import torch
import numpy as np
import logging
from torch.utils.data import DataLoader
import hydra
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from omegaconf import OmegaConf
import wandb

from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.policy.diffusion_unet_hybrid_method1_policy import DiffusionUnetHybridMethod1Policy
from diffusion_policy.model.diffusion.ema_model import EMAModel

# Suppress verbose logging from robosuite/EGL
logging.getLogger('root').setLevel(logging.WARNING)


class TrainMethod1StagedUnetHybridWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir)
        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        device = torch.device(cfg.training.device)

        # data
        dataset = hydra.utils.instantiate(cfg.dataset)
        # optional dataset subsetting for quick tests
        if hasattr(cfg, 'dataset_max_samples') and cfg.dataset_max_samples is not None:
            from torch.utils.data import Subset
            max_n = int(cfg.dataset_max_samples)
            indices = list(range(min(max_n, len(dataset))))
            dataset = Subset(dataset, indices)
        train_dataloader = DataLoader(
            dataset=dataset,
            **cfg.dataloader
        )

        # normalizer (use dataset-provided normalizer if available)
        base_ds = dataset
        # unwrap Subset to get original dataset for normalizer
        try:
            from torch.utils.data import Subset
            while isinstance(base_ds, Subset):
                base_ds = base_ds.dataset
        except Exception:
            pass
        normalizer = base_ds.get_normalizer() if hasattr(base_ds, 'get_normalizer') else None

        # build validation dataloader if dataset supports it
        val_dataloader = None
        if hasattr(base_ds, 'get_validation_dataset'):
            try:
                val_dataset = base_ds.get_validation_dataset()
                # if training subset was applied, we do not subset validation further
                val_dataloader = DataLoader(
                    dataset=val_dataset,
                    **(cfg.val_dataloader if hasattr(cfg, 'val_dataloader') else cfg.dataloader),
                )
            except Exception as e:
                print(f"[Warning] Failed to create validation dataloader: {e}")
                val_dataloader = None

        # configure env runner for evaluation (if available)
        env_runner = None
        if hasattr(cfg.task, 'env_runner'):
            try:
                from diffusion_policy.env_runner.base_image_runner import BaseImageRunner
                env_runner: BaseImageRunner = hydra.utils.instantiate(
                    cfg.task.env_runner,
                    output_dir=self.output_dir
                )
                print(f"[Config] Environment runner configured for evaluation.")
            except Exception as e:
                print(f"[Warning] Failed to instantiate env_runner: {e}")
                print(f"[Warning] Evaluation will be skipped. To enable evaluation, install missing dependencies.")
                env_runner = None

        # configure wandb logging
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update({
            "output_dir": self.output_dir,
        })

        # staged loop
        horizon = cfg.policy.horizon
        guide_policy = None

        def move_policy_to_device(policy, device_obj, set_eval=False):
            """
            Recursively move policy and all nested guide_policies to device.
            Since guide_policy is stored as an attribute (not a submodule),
            it won't be automatically moved by .to(device)
            
            Args:
                policy: Policy to move
                device_obj: Target device
                set_eval: If True, set policy and all guide_policies to eval mode
            """
            policy.to(device_obj)
            if set_eval:
                policy.eval()
            # Recursively move guide_policy if it exists
            if hasattr(policy, 'guide_policy') and policy.guide_policy is not None:
                move_policy_to_device(policy.guide_policy, device_obj, set_eval=set_eval)

        for stage_idx in range(horizon):
            # Check if checkpoint exists for this stage (for resuming training)
            ckpt_path = os.path.join(self.output_dir, f'policy_stage_{stage_idx}.pt')
            stage_already_trained = os.path.exists(ckpt_path)
            
            if stage_already_trained:
                print(f"[Stage {stage_idx}] Checkpoint found at {ckpt_path}, loading and skipping training...")
                # Load the trained policy to use as guide for next stage
                policy: DiffusionUnetHybridMethod1Policy = hydra.utils.instantiate(
                    cfg.policy, stage_index=stage_idx, guide_policy=guide_policy
                )
                if normalizer is not None:
                    policy.set_normalizer(normalizer)
                
                # Load checkpoint
                ckpt = torch.load(ckpt_path, map_location='cpu')
                policy.load_state_dict(ckpt['state_dict'])
                policy.to(device)
                policy.eval()
                
                # Disable gradients
                for param in policy.parameters():
                    param.requires_grad = False
                
                # Use as guide for next stage
                guide_policy = policy
                print(f"[Stage {stage_idx}] Loaded from checkpoint, using as guide for next stage")
                continue
            
            # policy for this stage
            policy: DiffusionUnetHybridMethod1Policy = hydra.utils.instantiate(
                cfg.policy, stage_index=stage_idx, guide_policy=guide_policy
            )
            if normalizer is not None:
                policy.set_normalizer(normalizer)
            # Move policy and all nested guide_policies to device
            # Set guide_policies to eval mode (they should not be trained)
            move_policy_to_device(policy, device, set_eval=False)
            # Set guide_policy to eval mode if it exists (should not accumulate gradients)
            if hasattr(policy, 'guide_policy') and policy.guide_policy is not None:
                policy.guide_policy.eval()
                # Disable gradients for guide_policy
                for param in policy.guide_policy.parameters():
                    param.requires_grad = False

            # Create optimizer with only current stage's parameters (not guide_policy parameters)
            # Since guide_policy is an attribute (not submodule), policy.parameters() should only
            # include current stage's parameters, but we verify this
            trainable_params = [p for p in policy.parameters() if p.requires_grad]
            if len(trainable_params) == 0:
                raise RuntimeError(f"[Stage {stage_idx}] No trainable parameters found!")
            optimizer = hydra.utils.instantiate(cfg.optimizer, trainable_params)
            # step LR per-epoch (not per-batch)
            # Add warmup support for fair comparison with baseline
            # Convert warmup steps (batches) to epochs for per-epoch stepping
            lr_warmup_steps = cfg.training.get('lr_warmup_steps', 0)
            batches_per_epoch = len(train_dataloader)
            lr_warmup_epochs = max(1, int(lr_warmup_steps / batches_per_epoch)) if lr_warmup_steps > 0 else 0
            num_epochs_total = cfg.training.num_epochs
            if lr_warmup_epochs > 0:
                # Create warmup + cosine scheduler
                # Warmup: linear from 0 to base_lr over lr_warmup_epochs
                # Then: cosine annealing from base_lr to 0 over remaining epochs
                def lr_lambda(epoch):
                    if epoch < lr_warmup_epochs:
                        # Linear warmup
                        return (epoch + 1) / lr_warmup_epochs
                    else:
                        # Cosine annealing after warmup
                        # Map epoch to [0, num_epochs_total - lr_warmup_epochs]
                        cosine_epoch = epoch - lr_warmup_epochs
                        cosine_max = num_epochs_total - lr_warmup_epochs
                        return 0.5 * (1 + np.cos(np.pi * cosine_epoch / cosine_max))
                lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
            else:
                lr_scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs_total)

            # EMA setup (per-stage)
            use_ema = bool(getattr(cfg.training, 'use_ema', False))
            ema = None
            if use_ema:
                # create a shadow copy of the current stage model only
                ema = hydra.utils.instantiate(cfg.ema, model=copy.deepcopy(policy.model))

            # training loop
            log_path = os.path.join(self.output_dir, f'logs_stage_{stage_idx}.json.txt')
            scaler = torch.cuda.amp.GradScaler(enabled=cfg.training.amp)
            num_epochs = int(cfg.training.num_epochs)
            print(f"[Stage {stage_idx}] Training for {num_epochs} epoch(s)")
            with JsonLogger(log_path) as json_logger:
                for local_epoch_idx in range(num_epochs):
                    step_log = {}
                    train_losses = []
                    with tqdm.tqdm(train_dataloader, desc=f"Stage {stage_idx} epoch {self.epoch}",
                                   leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                        for batch_idx, batch in enumerate(tepoch):
                            batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))

                            with torch.cuda.amp.autocast(enabled=cfg.training.amp):
                                raw_loss = policy.compute_loss(batch)
                                loss = raw_loss / cfg.training.gradient_accumulate_every
                            scaler.scale(loss).backward()

                            # optimizer step on accumulation boundary
                            if (batch_idx + 1) % cfg.training.gradient_accumulate_every == 0:
                                if cfg.training.grad_clip_norm is not None:
                                    scaler.unscale_(optimizer)
                                    # Only clip gradients for trainable parameters (current stage only)
                                    trainable_params = [p for p in policy.parameters() if p.requires_grad]
                                    if len(trainable_params) > 0:
                                        torch.nn.utils.clip_grad_norm_(
                                            trainable_params, cfg.training.grad_clip_norm
                                        )
                                scaler.step(optimizer)
                                scaler.update()
                                optimizer.zero_grad(set_to_none=True)

                                # update EMA after optimizer step
                                if use_ema and (ema is not None):
                                    ema.step(policy.model)

                            raw_loss_cpu = raw_loss.item()
                            tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                            train_losses.append(raw_loss_cpu)
                            step_log = {
                                'train_loss': raw_loss_cpu,
                                'global_step': self.global_step,
                                'epoch': self.epoch,
                                'local_epoch': local_epoch_idx,
                                'lr': optimizer.param_groups[0]['lr'],
                                'stage_index': stage_idx
                            }
                            
                            # log to wandb
                            wandb_run.log(step_log, step=self.global_step)

                            # respect max_train_steps when set
                            hit_step_cap = (
                                cfg.training.max_train_steps is not None and
                                (batch_idx + 1) >= int(cfg.training.max_train_steps)
                            )
                            is_last_batch = hit_step_cap or (batch_idx == (len(train_dataloader)-1))
                            if not is_last_batch:
                                self.global_step += 1
                            else:
                                # if we hit step cap, break the loop early
                                if hit_step_cap:
                                    break

                    # end epoch: advance LR scheduler
                    self.epoch += 1
                    lr_scheduler.step()
                    epoch_log = copy.deepcopy(step_log)
                    epoch_log['train_loss_avg'] = sum(train_losses)/len(train_losses)
                    
                    # ========= eval for this epoch ==========
                    if env_runner is not None:
                        rollout_every = getattr(cfg.training, 'rollout_every', None)
                        eval_min_stage = int(getattr(cfg.training, 'eval_min_stage', 0))
                        if (stage_idx >= eval_min_stage) and (rollout_every is not None) and (self.epoch % rollout_every == 0):
                            policy.eval()
                            # Move guide chain to CPU to save GPU memory
                            guide_devices = []
                            current_guide = policy.guide_policy
                            while current_guide is not None:
                                guide_devices.append(next(current_guide.parameters()).device)
                                current_guide.to('cpu')
                                current_guide = current_guide.guide_policy if hasattr(current_guide, 'guide_policy') else None
                            
                            try:
                                print(f"[Stage {stage_idx}] Running evaluation at epoch {self.epoch}...")
                                runner_log = env_runner.run(policy)
                                epoch_log.update(runner_log)
                                print(f"[Stage {stage_idx}] Evaluation complete.")
                            except Exception as e:
                                print(f"[Stage {stage_idx}] WARNING: Epoch evaluation failed: {e}")
                            finally:
                                # Restore guide chain to original devices
                                current_guide = policy.guide_policy
                                device_idx = 0
                                while current_guide is not None:
                                    if device_idx < len(guide_devices):
                                        current_guide.to(guide_devices[device_idx])
                                        device_idx += 1
                                    current_guide = current_guide.guide_policy if hasattr(current_guide, 'guide_policy') else None
                                policy.train()

                    # ========= validation on dataset ==========
                    if val_dataloader is not None:
                        max_val_steps = getattr(cfg.training, 'max_val_steps', None)
                        val_losses = []
                        policy.eval()
                        with torch.no_grad():
                            with tqdm.tqdm(val_dataloader, desc=f"Validation stage {stage_idx} epoch {self.epoch}", leave=False, mininterval=cfg.training.tqdm_interval_sec) as vepoch:
                                for v_idx, v_batch in enumerate(vepoch):
                                    v_batch = dict_apply(v_batch, lambda x: x.to(device, non_blocking=True))
                                    v_loss = policy.compute_loss(v_batch)
                                    val_losses.append(float(v_loss.item()))
                                    if (max_val_steps is not None) and ((v_idx + 1) >= int(max_val_steps)):
                                        break
                        policy.train()
                        if len(val_losses) > 0:
                            epoch_log['val_loss_avg'] = sum(val_losses) / len(val_losses)

                    json_logger.log(epoch_log)
                    # log epoch summary to wandb
                    wandb_run.log({
                        'epoch_train_loss_avg': epoch_log['train_loss_avg'],
                        'epoch': self.epoch,
                        'stage_index': stage_idx,
                        **{k: v for k, v in epoch_log.items() if k.startswith('val_') or k.startswith('test_')}
                    }, step=self.global_step)
                    print(f"[Stage {stage_idx}] Completed epoch {local_epoch_idx + 1}/{num_epochs}")

            # save checkpoint for this stage
            ckpt = {'state_dict': policy.state_dict()}
            # also save EMA weights for the stage model when enabled
            if use_ema and (ema is not None):
                # replace model weights in a copy of policy for saving ema_state_dict
                ema_state = copy.deepcopy(policy.state_dict())
                # swap only the .model.* parameters to EMA
                for (k, v) in policy.model.state_dict().items():
                    ema_param = dict(ema.averaged_model.state_dict())[k]
                    # map into top-level policy state dict under 'model.' prefix if present
                # simpler: store EMA model weights separately
                ckpt['ema_model'] = ema.averaged_model.state_dict()
            if normalizer is not None:
                ckpt['normalizer'] = normalizer.state_dict()
            ckpt_path = os.path.join(self.output_dir, f'policy_stage_{stage_idx}.pt')
            torch.save(ckpt, ckpt_path)

            # final evaluation for this stage (if env_runner available)
            if env_runner is not None:
                eval_min_stage = int(getattr(cfg.training, 'eval_min_stage', 0))
                if stage_idx >= eval_min_stage:
                    policy.eval()
                    # optionally evaluate with EMA weights if enabled
                    if use_ema and (ema is not None):
                        # swap model weights to EMA for eval
                        orig_state = copy.deepcopy(policy.model.state_dict())
                        policy.model.load_state_dict(ema.averaged_model.state_dict(), strict=False)
                    
                    # Move guide chain to CPU to save GPU memory during evaluation
                    # This prevents OOM errors with long guide chains
                    guide_devices = []
                    current_guide = policy.guide_policy
                    while current_guide is not None:
                        guide_devices.append(next(current_guide.parameters()).device)
                        current_guide.to('cpu')
                        current_guide = current_guide.guide_policy if hasattr(current_guide, 'guide_policy') else None
                    
                    try:
                        print(f"[Stage {stage_idx}] Running final evaluation...")
                        runner_log = env_runner.run(policy)
                        # save eval log for this stage (handle Video objects from wandb)
                        eval_log_dict = {}
                        for key, value in runner_log.items():
                            try:
                                # Check if value is a wandb Video object
                                if hasattr(value, '_path'):
                                    eval_log_dict[key] = value._path
                                else:
                                    eval_log_dict[key] = value
                            except (AttributeError, TypeError):
                                eval_log_dict[key] = value
                        eval_log_path = os.path.join(self.output_dir, f'eval_stage_{stage_idx}.json')
                        json.dump(eval_log_dict, open(eval_log_path, 'w'), indent=2, sort_keys=True)
                        print(f"[Stage {stage_idx}] Final evaluation complete. Metrics saved to {eval_log_path}")
                        print(f"[Stage {stage_idx}] Evaluation metrics: {runner_log}")
                    except Exception as e:
                        print(f"[Stage {stage_idx}] WARNING: Evaluation failed with error: {e}")
                        print(f"[Stage {stage_idx}] Continuing training despite evaluation failure...")
                        import traceback
                        traceback.print_exc()
                    finally:
                        # Restore guide chain to original devices
                        current_guide = policy.guide_policy
                        device_idx = 0
                        while current_guide is not None:
                            if device_idx < len(guide_devices):
                                current_guide.to(guide_devices[device_idx])
                                device_idx += 1
                            current_guide = current_guide.guide_policy if hasattr(current_guide, 'guide_policy') else None
                        
                        # restore original weights if we swapped to EMA
                        if use_ema and (ema is not None):
                            policy.model.load_state_dict(orig_state, strict=False)

            # use trained policy as guide for next stage (guides should be in eval mode)
            policy.eval()
            
            # Ensure the policy itself and entire guide chain are on the training device
            # This is critical because evaluation may have moved models to CPU
            policy.to(device)
            current_guide = policy.guide_policy
            while current_guide is not None:
                current_guide.to(device)
                current_guide = current_guide.guide_policy if hasattr(current_guide, 'guide_policy') else None
            
            guide_policy = policy
            print(f"[Stage {stage_idx}] Training complete. Saved checkpoint to {ckpt_path}")
            print(f"[Stage {stage_idx}] Policy and guide chain moved to {device} for next stage")
            
            # Clean up memory between stages
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print(f"[Stage {stage_idx}] GPU memory cleared for next stage")
        
        print(f"[All Stages] Method 1 training complete! Trained {horizon} stage(s).")


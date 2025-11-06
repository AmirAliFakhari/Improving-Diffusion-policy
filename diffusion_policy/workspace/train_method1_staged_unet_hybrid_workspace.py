import os
import copy
import json
import tqdm
import torch
import numpy as np
from torch.utils.data import DataLoader
import hydra
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.policy.diffusion_unet_hybrid_method1_policy import DiffusionUnetHybridMethod1Policy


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

        # staged loop
        horizon = cfg.policy.horizon
        guide_policy = None

        for stage_idx in range(horizon):
            # policy for this stage
            policy: DiffusionUnetHybridMethod1Policy = hydra.utils.instantiate(
                cfg.policy, stage_index=stage_idx, guide_policy=guide_policy
            )
            if normalizer is not None:
                policy.set_normalizer(normalizer)
            policy = policy.to(device)

            optimizer = hydra.utils.instantiate(cfg.optimizer, policy.parameters())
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
                                    torch.nn.utils.clip_grad_norm_(
                                        policy.parameters(), cfg.training.grad_clip_norm
                                    )
                                scaler.step(optimizer)
                                scaler.update()
                                optimizer.zero_grad(set_to_none=True)

                            raw_loss_cpu = raw_loss.item()
                            tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                            train_losses.append(raw_loss_cpu)
                            step_log = {
                                'train_loss': raw_loss_cpu,
                                'global_step': self.global_step,
                                'epoch': self.epoch,
                                'lr': optimizer.param_groups[0]['lr'],
                                'stage_index': stage_idx
                            }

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
                        if rollout_every is not None and (self.epoch % rollout_every == 0):
                            policy.eval()
                            print(f"[Stage {stage_idx}] Running evaluation at epoch {self.epoch}...")
                            runner_log = env_runner.run(policy)
                            epoch_log.update(runner_log)
                            policy.train()
                            print(f"[Stage {stage_idx}] Evaluation complete.")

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
                    print(f"[Stage {stage_idx}] Completed epoch {local_epoch_idx + 1}/{num_epochs}")

            # save checkpoint for this stage
            ckpt = {'state_dict': policy.state_dict()}
            if normalizer is not None:
                ckpt['normalizer'] = normalizer.state_dict()
            ckpt_path = os.path.join(self.output_dir, f'policy_stage_{stage_idx}.pt')
            torch.save(ckpt, ckpt_path)

            # final evaluation for this stage (if env_runner available)
            if env_runner is not None:
                policy.eval()
                print(f"[Stage {stage_idx}] Running final evaluation...")
                runner_log = env_runner.run(policy)
                # save eval log for this stage (handle Video objects from wandb)
                eval_log_dict = {}
                for key, value in runner_log.items():
                    try:
                        import wandb
                        if isinstance(value, wandb.sdk.data_types.video.Video):
                            eval_log_dict[key] = value._path
                        else:
                            eval_log_dict[key] = value
                    except (ImportError, AttributeError):
                        eval_log_dict[key] = value
                eval_log_path = os.path.join(self.output_dir, f'eval_stage_{stage_idx}.json')
                json.dump(eval_log_dict, open(eval_log_path, 'w'), indent=2, sort_keys=True)
                print(f"[Stage {stage_idx}] Final evaluation complete. Metrics saved to {eval_log_path}")
                print(f"[Stage {stage_idx}] Evaluation metrics: {runner_log}")

            # use trained policy as guide for next stage
            guide_policy = policy.eval()
            print(f"[Stage {stage_idx}] Training complete. Saved checkpoint to {ckpt_path}")
        
        print(f"[All Stages] Method 1 training complete! Trained {horizon} stage(s).")


from typing import Dict, Optional
import copy
import torch
import torch.nn.functional as F
from einops import reduce

from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusion_policy.common.robomimic_config_util import get_robomimic_config
from robomimic.algo import algo_factory
import robomimic.utils.obs_utils as ObsUtils
import torch.nn as nn
import diffusion_policy.model.vision.crop_randomizer as dmvc
import robomimic.models.base_nets as rmbn
from diffusion_policy.common.pytorch_util import replace_submodules
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D


class DiffusionUnetHybridMethod1Policy(BaseImagePolicy):
    """
    Method 1 (staged training along the sequence dimension):
    - Train a model for a fixed sequence index `stage_index`.
    - Condition earlier indices (< stage_index) using a previously trained
      guide policy's one-step denoised predictions at the same diffusion step.
    - Compute loss ONLY on the `stage_index` slice.
    """

    def __init__(self,
            shape_meta: dict,
            noise_scheduler: DDPMScheduler,
            horizon,
            n_action_steps,
            n_obs_steps,
            num_inference_steps=None,
            obs_as_global_cond=True,
            crop_shape=(76, 76),
            diffusion_step_embed_dim=256,
            down_dims=(256,512,1024),
            kernel_size=5,
            n_groups=8,
            cond_predict_scale=True,
            obs_encoder_group_norm=False,
            eval_fixed_crop=False,
            # staged-training params
            stage_index: int = 0,
            guide_policy: Optional[BaseImagePolicy] = None,
            # parameters passed to step
            **kwargs):
        super().__init__()

        # parse shape_meta
        action_shape = shape_meta['action']['shape']
        assert len(action_shape) == 1
        action_dim = action_shape[0]
        obs_shape_meta = shape_meta['obs']
        obs_config = {
            'low_dim': [],
            'rgb': [],
            'depth': [],
            'scan': []
        }
        obs_key_shapes = dict()
        for key, attr in obs_shape_meta.items():
            shape = attr['shape']
            obs_key_shapes[key] = list(shape)
            typ = attr.get('type', 'low_dim')
            if typ == 'rgb':
                obs_config['rgb'].append(key)
            elif typ == 'low_dim':
                obs_config['low_dim'].append(key)
            else:
                raise RuntimeError(f"Unsupported obs type: {typ}")

        # robomimic obs encoder configuration (mirrors existing image policies)
        config = get_robomimic_config(
            algo_name='bc_rnn',
            hdf5_type='image',
            task_name='square',
            dataset_type='ph')
        with config.unlocked():
            config.observation.modalities.obs = obs_config
            if crop_shape is None:
                for key, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == 'CropRandomizer':
                        modality['obs_randomizer_class'] = None
            else:
                ch, cw = crop_shape
                for key, modality in config.observation.encoder.items():
                    if modality.obs_randomizer_class == 'CropRandomizer':
                        modality.obs_randomizer_kwargs.crop_height = ch
                        modality.obs_randomizer_kwargs.crop_width = cw

        ObsUtils.initialize_obs_utils_with_config(config)
        policy = algo_factory(
            algo_name=config.algo_name,
            config=config,
            obs_key_shapes=obs_key_shapes,
            ac_dim=action_dim,
            device='cpu',
        )
        obs_encoder = policy.nets['policy'].nets['encoder'].nets['obs']
        if obs_encoder_group_norm:
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(
                    num_groups=x.num_features//16,
                    num_channels=x.num_features)
            )
        if eval_fixed_crop:
            replace_submodules(
                root_module=obs_encoder,
                predicate=lambda x: isinstance(x, rmbn.CropRandomizer),
                func=lambda x: dmvc.CropRandomizer(
                    input_shape=x.input_shape,
                    crop_height=x.crop_height,
                    crop_width=x.crop_width,
                    num_crops=x.num_crops,
                    pos_enc=x.pos_enc
                )
            )
        obs_feature_dim = obs_encoder.output_shape()[0]

        input_dim = action_dim + obs_feature_dim
        global_cond_dim = None
        if obs_as_global_cond:
            input_dim = action_dim
            global_cond_dim = obs_feature_dim * n_obs_steps

        self.obs_encoder = obs_encoder
        self.model = ConditionalUnet1D(
            input_dim=input_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale
        )

        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0 if obs_as_global_cond else obs_feature_dim,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.obs_as_global_cond = obs_as_global_cond
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps

        # staged-training attributes
        self.stage_index = int(stage_index)
        self.guide_policy = guide_policy  # optional previous-stage policy

    # ========= inference  ============
    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    # ========= training ============
    def compute_loss(self, batch):
        # normalize input
        assert 'valid_mask' not in batch
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        batch_size = nactions.shape[0]
        horizon = nactions.shape[1]

        # build conditioning
        local_cond = None
        global_cond = None
        trajectory = nactions
        cond_data = trajectory
        if self.obs_as_global_cond:
            this_nobs = dict_apply(nobs,
                lambda x: x[:,:self.n_obs_steps,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            global_cond = nobs_features.reshape(batch_size, -1)
        else:
            this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            nobs_features = nobs_features.reshape(batch_size, horizon, -1)
            cond_data = torch.cat([nactions, nobs_features], dim=-1)
            trajectory = cond_data.detach()

        # masks
        condition_mask = self.mask_generator(trajectory.shape)

        # staged condition along sequence: indices < stage_index are conditioned
        device = trajectory.device
        idx = torch.full((batch_size,), self.stage_index, device=device).long()
        arange_h = torch.arange(0, horizon, device=device).unsqueeze(0).expand(batch_size, horizon)
        cond2d_mask = (arange_h < idx.unsqueeze(1)).unsqueeze(-1).expand(batch_size, horizon, trajectory.shape[-1])

        # noise + timestep
        noise = torch.randn(trajectory.shape, device=device)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                                  (batch_size,), device=device).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)

        # only compute loss at the target stage index
        loss_mask_k = (arange_h == idx.unsqueeze(1)).unsqueeze(-1).expand(batch_size, horizon, trajectory.shape[-1])
        loss_mask = loss_mask_k & (~condition_mask)

        # apply observation conditioning
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        # build guided prior using previous stage policy if provided
        with torch.no_grad():
            if self.guide_policy is not None:
                # match conditioning interface expected by the guide model
                guide_pred = self.guide_policy.model(
                    noisy_trajectory, timesteps,
                    local_cond=local_cond,
                    global_cond=global_cond
                )
            else:
                guide_pred = self.model(noisy_trajectory, timesteps,
                    local_cond=local_cond, global_cond=global_cond)

        # convert predicted noise to prev sample for conditioning
        prior_traj = []
        for i in range(guide_pred.shape[0]):
            one_prev = self.noise_scheduler.step(
                guide_pred[i].unsqueeze(0), timesteps[i], noisy_trajectory[i].unsqueeze(0)
            ).prev_sample
            prior_traj.append(one_prev)
        prior_traj = torch.cat(prior_traj, dim=0)

        conditioned_input = torch.where(cond2d_mask, prior_traj, noisy_trajectory)

        # predict with our current stage model; pass stage index as integer embedding via kwarg if model supports
        pred = self.model(conditioned_input, timesteps,
            local_cond=local_cond, global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        loss = loss.mean()
        return loss





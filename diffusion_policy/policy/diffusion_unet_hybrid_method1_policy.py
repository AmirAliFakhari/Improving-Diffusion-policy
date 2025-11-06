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

    def conditional_sample(self, 
            condition_data, condition_mask,
            local_cond=None, global_cond=None,
            generator=None,
            # keyword arguments to scheduler.step
            **kwargs
            ):
        """
        Staged conditional sampling: matches training procedure
        
        At each diffusion timestep, use guide.model() for one-step prediction
        to condition earlier indices, then predict with current model.
        """
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape, 
            dtype=condition_data.dtype,
            device=condition_data.device,
            generator=generator)
    
        # set step values
        scheduler.set_timesteps(self.num_inference_steps)

        # Create mask for staged conditioning: indices < stage_index are conditioned
        device = trajectory.device
        batch_size = trajectory.shape[0]
        horizon = trajectory.shape[1]
        idx = torch.full((batch_size,), self.stage_index, device=device).long()
        arange_h = torch.arange(0, horizon, device=device).unsqueeze(0).expand(batch_size, horizon)
        cond2d_mask = (arange_h < idx.unsqueeze(1)).unsqueeze(-1).expand(batch_size, horizon, trajectory.shape[-1])

        for t in scheduler.timesteps:
            # 1. apply observation conditioning
            trajectory[condition_mask] = condition_data[condition_mask]

            # 2. For staged training: use guide policy for earlier timesteps
            # This matches the training procedure in compute_loss()
            if self.guide_policy is not None:
                with torch.no_grad():
                    # Get guide's one-step prediction at this diffusion timestep
                    guide_pred = self.guide_policy.model(
                        trajectory, t,
                        local_cond=local_cond,
                        global_cond=global_cond
                    )
                    # Convert to prev sample
                    guide_prev = scheduler.step(
                        guide_pred, t, trajectory
                    ).prev_sample
                    # Condition earlier timesteps with guide policy
                    trajectory = torch.where(cond2d_mask, guide_prev, trajectory)

            # 3. predict model output
            model_output = model(trajectory, t, 
                local_cond=local_cond, global_cond=global_cond)
            
            # Due to downsampling/upsampling architecture, the model may output a different length
            # For horizon=3, the model outputs length 4. We'll truncate/pad to match.
            if trajectory.shape != model_output.shape:
                if model_output.shape[1] > trajectory.shape[1]:
                    # Model outputs longer - truncate to match trajectory
                    model_output = model_output[:, :trajectory.shape[1], :]
                elif model_output.shape[1] < trajectory.shape[1]:
                    # Model outputs shorter - pad to match trajectory
                    pad_size = trajectory.shape[1] - model_output.shape[1]
                    model_output = torch.cat([
                        model_output,
                        torch.zeros(model_output.shape[0], pad_size, model_output.shape[2],
                                   device=model_output.device, dtype=model_output.dtype)
                    ], dim=1)

            # 4. compute previous image: x_t -> x_t-1
            trajectory = scheduler.step(
                model_output, t, trajectory, 
                generator=generator,
                **kwargs
                ).prev_sample
        
        # finally make sure conditioning is enforced
        trajectory[condition_mask] = condition_data[condition_mask]        

        return trajectory

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: must include "obs" key (or can be the obs dict directly)
        result: must include "action" key
        """
        assert 'past_action' not in obs_dict # not implemented yet
        
        # Handle both formats: obs_dict['obs'] or obs_dict directly
        if 'obs' in obs_dict:
            obs_input = obs_dict['obs']
        else:
            obs_input = obs_dict
        
        # Filter out keys that aren't in the normalizer (e.g., 'object' key from environment)
        # But keep all keys for the encoder
        normalizer_keys = set(self.normalizer.params_dict.keys())
        obs_input_for_encoder = obs_input  # Use all keys for encoder
        obs_input_for_normalizer = {k: v for k, v in obs_input.items() if k in normalizer_keys}
        
        # normalize input (only keys that are in normalizer)
        nobs = self.normalizer.normalize(obs_input_for_normalizer)
        value = next(iter(nobs.values()))
        B, To = value.shape[:2]
        # Due to downsampling/upsampling architecture, odd-length sequences become even-length
        # If horizon=3, the model will output length 4, so we need to use horizon=4
        # This is a quirk of the Conv1d downsampling/upsampling layers
        T = self.horizon
        if T == 3:
            # Model architecture outputs length 4 for input length 3
            T = 4
        Da = self.action_dim
        Do = self.obs_feature_dim
        To = self.n_obs_steps

        # build input
        device = self.device
        dtype = self.dtype

        # handle different ways of passing observation
        local_cond = None
        global_cond = None
        if self.obs_as_global_cond:
            # condition through global feature
            # Use original obs_input for encoder (has all keys including images)
            this_nobs = dict_apply(obs_input_for_encoder, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, Do
            global_cond = nobs_features.reshape(B, -1)
            # empty data for action
            cond_data = torch.zeros(size=(B, T, Da), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        else:
            # condition through impainting
            # Use original obs_input for encoder (has all keys including images)
            this_nobs = dict_apply(obs_input_for_encoder, lambda x: x[:,:To,...].reshape(-1,*x.shape[2:]))
            nobs_features = self.obs_encoder(this_nobs)
            # reshape back to B, To, Do
            nobs_features = nobs_features.reshape(B, To, -1)
            cond_data = torch.zeros(size=(B, T, Da+Do), device=device, dtype=dtype)
            cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
            cond_data[:,:To,Da:] = nobs_features
            cond_mask[:,:To,Da:] = True

        # run sampling
        nsample = self.conditional_sample(
            cond_data, 
            cond_mask,
            local_cond=local_cond,
            global_cond=global_cond,
            **self.kwargs)
        
        # unnormalize prediction
        naction_pred = nsample[...,:Da]
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        # Truncate to original horizon if needed (e.g., if model output length 4 but horizon=3)
        if action_pred.shape[1] > self.horizon:
            action_pred = action_pred[:, :self.horizon, :]

        # get action
        start = To - 1
        end = start + self.n_action_steps
        action = action_pred[:,start:end]
        
        result = {
            'action': action,
            'action_pred': action_pred
        }
        return result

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

        # compute loss at all indices up to and including the target stage index
        # Stage K trains on indices 0 to K (not just K), so it can provide good predictions
        # for all earlier indices when used as a guide for later stages
        loss_mask_k = (arange_h <= idx.unsqueeze(1)).unsqueeze(-1).expand(batch_size, horizon, trajectory.shape[-1])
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





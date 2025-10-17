from typing import Union
import torch
import torch.nn as nn
from diffusion_policy.model.diffusion.positional_embedding import SinusoidalPosEmb
import einops
from einops.layers.torch import Rearrange

class ConditionalMlp(nn.Module):
    def __init__(
        self,
        input_dim,
        local_cond_dim=None,
        global_cond_dim=None,
        diffusion_step_embed_dim=256,
        sequence_step_embed_dim=256,
        hidden_dims=[256, 512, 256],
        cond_predict_scale=False,
    ):
        super().__init__()
        self.cond_predict_scale = cond_predict_scale
        self.mid_dim = hidden_dims[-1]

        # 1. main model
        model_list = []
        all_dim = [input_dim * 2] + hidden_dims
        for i, (dim_in, dim_out) in enumerate(zip(all_dim[0:-1], all_dim[1:])):
            if i == len(all_dim)-2:
                model_list.append(nn.Linear(dim_in, dim_out))
            else:
                model_list.append(nn.Linear(dim_in, dim_out))
                model_list.append(nn.ReLU())
        self.mlp = nn.Sequential(*model_list)

        print(self.mlp)

        # 2. proj layer
        self.proj_layer = nn.Sequential(
            nn.Linear(all_dim[-1], 4*all_dim[-1]),
            nn.Mish(),
            nn.Linear(4*all_dim[-1], input_dim)
        )

        # 3. diffusion tiemstep embed
        dsed = diffusion_step_embed_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )        

        sedim = sequence_step_embed_dim
        self.sequence_step_encoder = nn.Sequential(
            SinusoidalPosEmb(sedim),
            nn.Linear(sedim, sedim*4),
            nn.Mish(),
            nn.Linear(sedim*4, sedim)
        )

        # 4. cond encoder
        cond_dim = global_cond_dim + dsed + sedim
        cond_hidden_dim = all_dim[-1]
        if cond_predict_scale:
            cond_hidden_dim = all_dim[-1] * 2
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, cond_hidden_dim)
        )

    def forward(self, 
            x_t_k: torch.Tensor,
            x_pret_prek: torch.Tensor,
            timestep: Union[torch.Tensor, float, int],
            k: Union[torch.Tensor, float, int],
            local_cond=None, global_cond=None, **kwargs):
        """
        x_t_k, x_pret_prek: (B,input_dim)
        timestep: (B,) or int, diffusion step
        k: (B,) or int, sequence step
        local_cond: (B,T,local_cond_dim)
        global_cond: (B,global_cond_dim)
        output: (B,T,input_dim)
        """

         # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=x_t_k.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(x_t_k.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(x_t_k.shape[0])

        sesteps = k
        if not torch.is_tensor(sesteps):
            sesteps = torch.tensor([sesteps], dtype=torch.long, device=x_t_k.device)
        elif torch.is_tensor(sesteps) and len(sesteps.shape) == 0:
            sesteps = sesteps[None].to(x_t_k.device)
        sesteps = sesteps.expand(x_t_k.shape[0])

        diffusion_step_feature = self.diffusion_step_encoder(timesteps)
        sequence_step_feature = self.sequence_step_encoder(sesteps)

        if global_cond is not None:
            global_feature = torch.cat([
                diffusion_step_feature, sequence_step_feature, global_cond
            ], dim=-1)     

        x = torch.cat([x_pret_prek, x_t_k], dim=-1)
        out = self.mlp(x)

        cond_embed = self.cond_encoder(global_feature)
        if self.cond_predict_scale:
            cond_embed = cond_embed.reshape(cond_embed.shape[0], 2, self.mid_dim)
            scale = cond_embed[:, 0]
            bias = cond_embed[:, 1]
            out = scale * out + bias
        else:
            out = out + cond_embed

        out = self.proj_layer(out)

        return out        


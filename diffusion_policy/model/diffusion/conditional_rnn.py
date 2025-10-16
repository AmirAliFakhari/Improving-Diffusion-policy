
from typing import Union
import torch
import torch.nn as nn
from diffusion_policy.model.diffusion.positional_embedding import SinusoidalPosEmb
import einops
from einops.layers.torch import Rearrange

class ConditionalRNN(nn.Module):
    def __init__(
        self,
        input_dim,
        local_cond_dim=None,
        global_cond_dim=None,
        diffusion_step_embed_dim=256,
        num_layers=4,
        hidden_size=256,
        rnn_bias=True,
        rnn_dropout=0.0,
        rnn_activation="tanh",
        cond_predict_scale=False,
    ):
        
        super().__init__()

        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.input_dim = input_dim
        self.cond_predict_scale = cond_predict_scale

        # 1. rnn model
        self.rnn = nn.RNN(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity=rnn_activation,
            bias=rnn_bias,
            batch_first=True,
            dropout=rnn_dropout
        )

        # 2. proj layer
        self.proj_layer = nn.Sequential(
            nn.Linear(hidden_size, 4*hidden_size),
            nn.Mish(),
            nn.Linear(4*hidden_size, input_dim)
        )

        # 3. diffusion timestep embed
        dsed = diffusion_step_embed_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed),
            nn.Linear(dsed, dsed * 4),
            nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )

        # 4. cond encoder
        cond_dim = global_cond_dim + dsed
        cond_hidden_dim = hidden_size
        if cond_predict_scale:
            cond_hidden_dim = hidden_size * 2
        self.cond_encoder = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, cond_hidden_dim),
        )

    def forward(self, 
            sample: torch.Tensor,
            timestep: Union[torch.Tensor, float, int],
            local_cond=None, global_cond=None, **kwargs):
        """
        x: (B,T,input_dim)
        timestep: (B,) or int, diffusion step
        local_cond: (B,T,local_cond_dim)
        global_cond: (B,global_cond_dim)
        output: (B,T,input_dim)
        """

        # 1. time
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            # TODO: this requires sync between CPU and GPU. So try to pass timesteps as tensors if you can
            timesteps = torch.tensor([timesteps], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps) and len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timesteps.expand(sample.shape[0])

        global_feature = self.diffusion_step_encoder(timesteps)

        if global_cond is not None:
            global_feature = torch.cat([
                global_feature, global_cond
            ], dim=-1)

        # 2. rnn
        x = sample
        h_init = torch.zeros((self.num_layers, x.shape[0], self.hidden_size), dtype=x.dtype, device=x.device)
        output, h_n = self.rnn(x, h_init)
        # output: (B, T, hidden_size)
        # h_n: (num_layers, B, hidden_size)

        # 3. condition
        cond_embed = self.cond_encoder(global_feature)
        if self.cond_predict_scale:
            cond_embed = cond_embed.reshape(cond_embed.shape[0], 2, self.hidden_size)
            scale = cond_embed[:, 0, :].unsqueeze(1)
            bias = cond_embed[:, 1, :].unsqueeze(1)
            output = scale * output + bias
        else:
            output = output + cond_embed.unsqueeze(1)

        # 4. project
        output = self.proj_layer(output)

        return output
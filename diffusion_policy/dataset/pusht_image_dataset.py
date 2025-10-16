from typing import Dict
import torch
import numpy as np
import copy
from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import (
    SequenceSampler, get_val_mask, downsample_mask)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.common.normalize_util import get_image_range_normalizer

class PushTImageDataset(BaseImageDataset):
    def __init__(self,
            zarr_path, 
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None
            ):
        
        super().__init__()
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, keys=['img', 'state', 'action'])
        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes, 
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask, 
            max_n=max_train_episodes, 
            seed=seed)

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=horizon,
            pad_before=pad_before, 
            pad_after=pad_after,
            episode_mask=train_mask)
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer, 
            sequence_length=self.horizon,
            pad_before=self.pad_before, 
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        data = {
            'action': self.replay_buffer['action'],
            'agent_pos': self.replay_buffer['state'][...,:2]
        }
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        normalizer['image'] = get_image_range_normalizer()
        return normalizer

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        agent_pos = sample['state'][:,:2].astype(np.float32) # (agent_posx2, block_posex3)
        image = np.moveaxis(sample['img'],-1,1)/255

        data = {
            'obs': {
                'image': image, # T, 3, 96, 96
                'agent_pos': agent_pos, # T, 2
            },
            'action': sample['action'].astype(np.float32) # T, 2
        }
        return data
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        torch_data = dict_apply(data, torch.from_numpy)
        return torch_data

def to_device(a: torch.Tensor, device: str):
    
    return a.to(device, non_blocking=True)

class PushTImageGPUDataset(BaseImageDataset):
    def __init__(self,
            zarr_path, 
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None,
            device='cuda:0'
            ):
        
        # 首先创建原始数据集但不预加载
        self.original_dataset = PushTImageDataset(
            zarr_path, horizon, pad_before, pad_after, seed, val_ratio, max_train_episodes
        )
        
        self.device = device
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after
        
        print("Preloading PushT dataset to GPU...")
        self.preloaded_data = []
        
        # 分批预加载避免内存峰值
        batch_size = 1000  # 调整这个值
        total_samples = len(self.original_dataset.sampler)
        
        for start_idx in range(0, total_samples, batch_size):
            end_idx = min(start_idx + batch_size, total_samples)
            batch_data = []
            
            for idx in range(start_idx, end_idx):
                # 获取原始数据
                sample = self.original_dataset.sampler.sample_sequence(idx)
                data = self.original_dataset._sample_to_data(sample)
                # 转换为torch tensor并移到GPU
                torch_data = dict_apply(data, torch.from_numpy)
                torch_data = dict_apply(torch_data, lambda x: to_device(x, device=self.device))
                
                batch_data.append(torch_data)
            
            self.preloaded_data.extend(batch_data)
            
            if start_idx % 1000 == 0:
                print(f"Preloaded {start_idx}/{total_samples} samples")
        
        print(f"Successfully preloaded {len(self.preloaded_data)} sequences to GPU")
        
        # # 释放原始数据集的replay buffer以节省内存
        # self.original_dataset.replay_buffer = None
        # self.original_dataset.sampler = None

    def __len__(self) -> int:
        return len(self.preloaded_data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 直接返回预加载的GPU数据
        return self.preloaded_data[idx]

    def get_validation_dataset(self):
        # 验证集通常不需要预加载到GPU
        return self.original_dataset.get_validation_dataset()

    def get_normalizer(self, mode='limits', **kwargs):
        return self.original_dataset.get_normalizer(mode, **kwargs)


def test():
    import os
    zarr_path = os.path.expanduser('~/dev/diffusion_policy/data/pusht/pusht_cchi_v7_replay.zarr')
    dataset = PushTImageDataset(zarr_path, horizon=16)

    # from matplotlib import pyplot as plt
    # normalizer = dataset.get_normalizer()
    # nactions = normalizer['action'].normalize(dataset.replay_buffer['action'])
    # diff = np.diff(nactions, axis=0)
    # dists = np.linalg.norm(np.diff(nactions, axis=0), axis=-1)

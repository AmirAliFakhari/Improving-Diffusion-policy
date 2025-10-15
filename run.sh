#!/bin/bash

nohup python train.py \
    --config-dir=. \
    --config-name=image_pusht_diffusion_policy_cnn_addk.yaml \
    training.seed=42 \
    training.device=cuda:2 \
    hydra.run.dir='data/outputs/${now:%Y.%m.%d}/${now:%H.%M.%S}${name}${task_name}' \
    > nohup_addk.out 2>&1 &
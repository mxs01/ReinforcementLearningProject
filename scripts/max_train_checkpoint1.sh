#!/bin/bash

set -euo pipefail

if [ ! -f .env ]; then
    echo "Error: .env file not found" >&2
    exit 1
fi

source .env

if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "Error: WANDB_API_KEY is not set" >&2
    exit 1
fi

echo "Distributional SAC with risk-neutral distortion"

python3 src/train_checkpoint_1.py --no_display \
    --timesteps 500000 \
    --batch_size 256 \
    --policy_lr 0.0003 \
    --critic_lr 0.0003 \
    --tau 0.005 \
    --gamma 0.99 \
    --alpha_init 0.5 \
    --alpha_lr 0.0001 \
    --target_entropy -1.0 \
    --lr_warmup_steps 1000 \
    --warmup_steps 10000 \
    --train_frequency 1 \
    --eval_frequency 5000 \
    --action_repeats 1 \
    --checkpoint_frequency 50000 \
    --agent_mode DISTRIBUTIONAL_SAC \
    --risk_distortion neutral
echo "DONE!"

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

project_dir="$HOME/Dokumente/ReinforcementLearningProject"

cd "$project_dir"

echo "Adapted opponent POOL"

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate rl_project


python3 src/train_league.py --no_display \
                                    --timesteps 10000000 \
                                    --batch_size 256 \
                                    --policy_lr 0.0001 \
                                    --critic_lr 0.0003 \
                                    --tau 0.002 \
                                    --gamma 0.99 \
                                    --alpha_init 0.5 \
                                    --alpha_lr 0.0001 \
                                    --lr_warmup_steps 1000 \
                                    --warmup_steps 25000 \
                                    --update_frequency 300 \
                                    --eval_frequency 5000 \
                                    --action_repeats 2 \
                                    --opponent_pool_size 12 \
                                    --checkpoint_frequency 50000 \
                                    --main_agent_snapshot_frequency 200 \
                                    --enable_main_exploiter \
                                    --agent_mode DISTRIBUTIONAL_SAC 

echo DONE!

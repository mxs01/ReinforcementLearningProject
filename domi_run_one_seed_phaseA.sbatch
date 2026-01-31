#!/bin/bash
#SBATCH --job-name=PPO_PhaseA
#SBATCH --cpus-per-task=4
#SBATCH --partition=week
#SBATCH --mem-per-cpu=3G
#SBATCH --gres=gpu:1
#SBATCH --time=0-12:00:00
#SBATCH --error=tcml_runs/job.%J.err
#SBATCH --output=tcml_runs/job.%J.out

set -euo pipefail

SEED="${1:?Missing SEED arg}"

project_dir="/home/mayer/RL/ReinforcementLearningProject"
container_img="/home/mayer/RL/ReinforcementLearningProject/container/hockey.sif"

cd "$project_dir"
mkdir -p tcml_runs

if [ ! -f .env ]; then
    echo "Error: .env file not found in $project_dir" >&2
    exit 1
fi

if ! grep -q '^WANDB_API_KEY=' .env; then
    echo "Error: WANDB_API_KEY is missing from .env (expected: WANDB_API_KEY=...)" >&2
    exit 1
fi

export WANDB_MODE=online
export WANDB__SERVICE_WAIT=300

# Clean run naming for W&B
export RUN_NAME="PPO_PhaseA_Weak_seed${SEED}"

singularity exec --nv --env-file .env \
    -B "$project_dir":/workspace \
    --pwd /workspace \
    "$container_img" \
    python3 /workspace/src/train_ppo.py \
        --agent_mode PPO \
        --seed "${SEED}" \
        --wandb_group "PPO_PhaseA_Weak" \
        --wandb_name_prefix "PPO_PhaseA_Weak" \
        --timesteps 2000000 \
        --action_repeats 1 \
        --policy_lr 0.0002 \
        --gamma 0.99 \
        --gae_lambda 0.95 \
        --rollout_len 2048 \
        --ppo_epochs 5 \
        --minibatch_size 128 \
        --clip_eps 0.2 \
        --ent_coef 0.005 \
        --vf_coef 0.5 \
        --max_grad_norm 0.5 \
        --target_kl 0.02 \
        --checkpoint_frequency 50000 \
        --eval_episodes 50 \
        --log_level INFO

echo DONE!

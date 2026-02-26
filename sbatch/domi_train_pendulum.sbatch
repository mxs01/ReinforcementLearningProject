#!/bin/bash

####
#a) Define slurm job parameters
####

#SBATCH --job-name=PPO_Pendulum_Sanity_Pink_Smooth
#SBATCH --mail-user=dominique.mayer@student.uni-tuebingen.de
#SBATCH --mail-type=ALL

# resources:

#SBATCH --partition=week
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --gres=gpu:1
#SBATCH --time=0-03:00:00

#SBATCH --error=/home/%u/RL/ReinforcementLearningProject/tcml_runs/pendulum_sanity_pink_smooth.%J.err
#SBATCH --output=/home/%u/RL/ReinforcementLearningProject/tcml_runs/pendulum_sanity_pink_smooth.%J.out


####
#c) Execute your file.
####

set -euo pipefail

project_dir="$HOME/RL/ReinforcementLearningProject"
container_img="$project_dir/container/hockey.sif"

cd "$project_dir"
mkdir -p tcml_runs

if [ ! -f "$project_dir/.env" ]; then
    echo "Error: $project_dir/.env file not found" >&2
    exit 1
fi

source "$project_dir/.env"

if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "Error: WANDB_API_KEY is not set" >&2
    exit 1
fi

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

export WANDB_MODE=online
export WANDB__SERVICE_WAIT=300
export PYTHONPATH="/workspace/src:${PYTHONPATH:-}"

TIMESTEPS="${TIMESTEPS_OVERRIDE:-700000}"
WANDB_GROUP="${WANDB_GROUP_OVERRIDE:-PPO_Pendulum_Sanity_Pink_Smooth}"
WANDB_PREFIX="${WANDB_PREFIX_OVERRIDE:-PPO_Pendulum_Sanity_Pink_Smooth}"

PINK_SCALE="${PINK_SCALE_OVERRIDE:-0.036}"

echo "[INFO] JOB_ID      : ${SLURM_JOB_ID}"
echo "[INFO] SEED        : 1"
echo "[INFO] TIMESTEPS   : ${TIMESTEPS}"
echo "[INFO] GROUP       : ${WANDB_GROUP}"
echo "[INFO] PREFIX      : ${WANDB_PREFIX}"
echo "[INFO] MODE        : PINK (SMOOTH)"
echo "[INFO] PINK_SCALE  : ${PINK_SCALE}"

singularity exec --nv \
    --env-file "$project_dir/.env" \
    -B "$project_dir":/workspace \
    --pwd /workspace \
    "$container_img" \
    python3 /workspace/src/train_checkpoint_1_ppo.py PPO --no_display \
        --seed 1 \
        --wandb_group "${WANDB_GROUP}" \
        --wandb_name_prefix "${WANDB_PREFIX}" \
        --log_level INFO \
        --timesteps "${TIMESTEPS}" \
        --warmup_steps 0 \
        --action_repeats 1 \
        --policy_lr 0.0003 \
        --gamma 0.99 \
        --gae_lambda 0.95 \
        --rollout_len 2048 \
        --ppo_epochs 4 \
        --minibatch_size 128 \
        --clip_eps 0.2 \
        --ent_coef 0.001 \
        --vf_coef 0.5 \
        --max_grad_norm 0.5 \
        --target_kl 0.015 \
        --use_tanh_squash \
        --log_lower_bound -2.0 \
        --log_upper_bound -0.5 \
        --noise_type pink \
        --noise_scale "${PINK_SCALE}" \
        --noise_beta 1.0 \
        --noise_reset_on_done

echo "DONE!"
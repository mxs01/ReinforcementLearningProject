#!/bin/bash

####
#a) Define slurm job parameters
####

#SBATCH --job-name=PPO_NoiseAbl_OU
#SBATCH --mail-user=dominique.mayer@student.uni-tuebingen.de
#SBATCH --mail-type=ALL

# resources:

#SBATCH --cpus-per-task=4
#SBATCH --partition=week
#SBATCH --mem-per-cpu=3G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00

#SBATCH --error=/home/%u/RL/ReinforcementLearningProject/tcml_runs/ou_s%a.%J.err
#SBATCH --output=/home/%u/RL/ReinforcementLearningProject/tcml_runs/ou_s%a.%J.out

#SBATCH --array=1-5
# 5 seeds via SLURM_ARRAY_TASK_ID


####
#c) Execute your file.
####

set -euo pipefail

SEED=${SLURM_ARRAY_TASK_ID}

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

export WANDB_MODE=online
export WANDB__SERVICE_WAIT=300
export PYTHONPATH="/workspace/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "PPO Noise Ablation (OU) - Seed ${SEED}"

# CAREFUL: 5 SEEDS WILL START AUTOMATICALLY DUE TO SLURM ARRAY
singularity exec --nv --env-file "$project_dir/.env" \
    -B "$project_dir":/workspace \
    --pwd /workspace \
    "$container_img" \
    python3 /workspace/src/train_multiple_settings_ppo.py PPO --no_display \
        --seed ${SEED} \
        --resume_path /workspace/checkpoints/PPO_PhaseA_Weak_seed3/step_1000000.pth \
        --wandb_group PPO_NoiseAblation_FixedMix \
        --wandb_name_prefix OU_s${SEED} \
        --timesteps 6000000 \
        --action_repeats 1 \
        \
        --opponent_mode curriculum \
        --curriculum "0:weak=0.5,strong=0.3,selfplay=0.2" \
        --selfplay_pool /workspace/snapshot_pool \
        \
        --checkpoint_frequency 50000 \
        --eval_episodes 100 \
        \
        --policy_lr 0.00007 \
        --gamma 0.99 \
        --gae_lambda 0.95 \
        --rollout_len 2048 \
        --ppo_epochs 3 \
        --minibatch_size 128 \
        --clip_eps 0.15 \
        --ent_coef 0.001 \
        --vf_coef 0.5 \
        --max_grad_norm 0.5 \
        --target_kl 0.01 \
        \
        --use_tanh_squash \
        --log_upper_bound 0.0 \
        --log_lower_bound -2.0 \
        \
        --noise_type ou \
        --noise_scale 0.019 \
        --noise_theta 0.15 \
        --noise_sigma 1.0 \
        --noise_reset_on_done

echo "OU TRAINING FINISHED!"
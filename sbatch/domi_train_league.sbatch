#!/bin/bash

####
#a) Define slurm job parameters
####

#SBATCH --job-name=PPO_C1_Run1_Pink_Stable_s12
#SBATCH --mail-user=dominique.mayer@student.uni-tuebingen.de
#SBATCH --mail-type=ALL

# resources:

#SBATCH --cpus-per-task=4
#SBATCH --partition=week
#SBATCH --mem-per-cpu=3G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00

#SBATCH --error=/home/%u/RL/ReinforcementLearningProject/tcml_runs/job.%J.err
#SBATCH --output=/home/%u/RL/ReinforcementLearningProject/tcml_runs/job.%J.out


####
#c) Execute your file.
####

set -euo pipefail

SEED=12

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

echo "[INFO] PPO League - Pink Stable"
echo "[INFO] SEED: ${SEED}"

singularity exec --nv --env-file "$project_dir/.env" \
    -B "$project_dir":/workspace \
    --pwd /workspace \
    "$container_img" \
    python3 /workspace/src/train_league_ppo.py PPO --no_display \
        --seed ${SEED} \
        --resume_path /workspace/checkpoints/best.pth \
        --wandb_group PPO_League_Final \
        --wandb_name_prefix Run1_Pink_Stable_s${SEED} \
        --timesteps 10000000 \
        --timesteps_main_only \
        --warmup_steps 0 \
        --action_repeats 1 \
        --opponent_pool_size 12 \
        --checkpoint_frequency 50000 \
        --eval_frequency 5000 \
        --eval_episodes 100 \
        --main_agent_snapshot_frequency 900 \
        --pfsp_epsilon 0.3 \
        --main_baseline_mix \
        --main_baseline_weak_pct 0.02 \
        --main_baseline_strong_pct 0.15 \
        --policy_lr 0.00007 \
        --gamma 0.99 \
        --gae_lambda 0.95 \
        --rollout_len 2048 \
        --ppo_epochs 2 \
        --minibatch_size 128 \
        --clip_eps 0.15 \
        --ent_coef 0.001 \
        --vf_coef 0.5 \
        --max_grad_norm 0.5 \
        --target_kl 0.01 \
        --log_upper_bound 0.0 \
        --log_lower_bound -2.0 \
        --use_tanh_squash \
        --noise_type pink \
        --noise_scale 0.036 \
        --noise_beta 1.0 \
        --noise_reset_on_done

echo "TRAINING FINISHED!"
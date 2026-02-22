#!/bin/bash
#SBATCH --job-name=PPO_LEAGUE_CURRICULUM
#SBATCH --cpus-per-task=4
#SBATCH --partition=week
#SBATCH --mem-per-cpu=3G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --error=tcml_runs/job.%J.err
#SBATCH --output=tcml_runs/job.%J.out

set -euo pipefail
SEED="${1:-1}"

project_dir="/home/mayer/RL/ReinforcementLearningProject"
container_img="/home/mayer/RL/ReinforcementLearningProject/container/hockey.sif"

cd "$project_dir"
mkdir -p tcml_runs

export WANDB_MODE=online
export WANDB__SERVICE_WAIT=300
export PYTHONPATH="/workspace/src:${PYTHONPATH:-}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

unset LEAGUE_FORCE_OPPONENT
unset LEAGUE_FORCE_OPPONENT_ID

export LEAGUE_SYNC_OPP_REWARD=1

MAIN_TIMESTEPS=10000000

singularity exec --nv --env-file .env \
  -B "$project_dir":/workspace \
  --pwd /workspace \
  "$container_img" \
  python3 /workspace/src/train_league.py \
    --agent_mode PPO \
    --seed 4 \
    --no_display \
    --timesteps ${MAIN_TIMESTEPS} \
    --timesteps_main_only \
    --warmup_steps 0 \
    --eval_frequency 20000 \
    --eval_episodes 50 \
    --action_repeats 1 \
    --opponent_pool_size 24 \
    --checkpoint_frequency 100000 \
    --main_agent_snapshot_frequency 250 \
    --pfsp_epsilon 0.85 \
    --enable_main_exploiter \
    --main_live_exploiter_pct 0.12 \
    --main_exploiter_snapshot_on_reset \
    --main_exploiter_min_games_before_reset 250 \
    --main_exploiter_reset_win_rate_threshold 0.55 \
    --main_baseline_mix \
    --main_baseline_weak_pct 0.15 \
    --main_baseline_strong_pct 0.20 \
    --main_bandpass_sampling \
    --main_bandpass_low 0.30 \
    --main_bandpass_high 0.70 \
    --main_bandpass_alpha 2.5 \
    --policy_lr 0.0002 \
    --gamma 0.99 \
    --gae_lambda 0.95 \
    --rollout_len 4096 \
    --ppo_epochs 8 \
    --minibatch_size 128 \
    --clip_eps 0.2 \
    --ent_coef 0.0025 \
    --vf_coef 0.5 \
    --max_grad_norm 0.5 \
    --target_kl 0.02
echo DONE
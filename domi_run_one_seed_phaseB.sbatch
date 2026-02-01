#!/bin/bash
#SBATCH --job-name=PPO_PhaseB_StrongEnd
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

export PYTHONPATH="/workspace/src:${PYTHONPATH:-}"

# =======================
# Phase B Configuration
# =======================

RESUME_PATH="/workspace/checkpoints/PPO_PhaseA_Weak_seed3292008989/step_1350000.pth"

# Original smooth curriculum + ab 1.2M offset 100% strong
# (Offsets sind relativ zu Phase-B Startstep)
CURRICULUM="0:weak=0.8,strong=0.2;300000:weak=0.6,strong=0.4;600000:weak=0.4,strong=0.6;900000:weak=0.2,strong=0.8;1200000:strong=1.0"

TIMESTEPS=2550000

WANDB_GROUP="PPO_PhaseB_Curriculum"
WANDB_PREFIX="PPO_PhaseB_StrongEnd"
RUN_TAG="phaseB_strongend_seed${SEED}"

TIMESTEPS="${TIMESTEPS_OVERRIDE:-$TIMESTEPS}"
CURRICULUM="${CURRICULUM_OVERRIDE:-$CURRICULUM}"
RESUME_PATH="${RESUME_PATH_OVERRIDE:-$RESUME_PATH}"

echo "[INFO] SEED       : $SEED"
echo "[INFO] RESUME_PATH: $RESUME_PATH"
echo "[INFO] TIMESTEPS  : $TIMESTEPS"
echo "[INFO] CURRICULUM : $CURRICULUM"
echo "[INFO] RUN_TAG    : $RUN_TAG"

singularity exec --nv --env-file .env \
    -B "$project_dir":/workspace \
    --pwd /workspace \
    "$container_img" \
    python3 /workspace/src/train_ppo.py \
        --agent_mode PPO \
        --seed "${SEED}" \
        --wandb_group "${WANDB_GROUP}" \
        --wandb_name_prefix "${WANDB_PREFIX}" \
        --log_level INFO \
        --timesteps "${TIMESTEPS}" \
        --action_repeats 1 \
        --policy_lr 0.00015 \
        --gamma 0.99 \
        --gae_lambda 0.95 \
        --rollout_len 2048 \
        --ppo_epochs 5 \
        --minibatch_size 128 \
        --clip_eps 0.2 \
        --ent_coef 0.005 \
        --vf_coef 0.5 \
        --max_grad_norm 0.5 \
        --target_kl 0.025 \
        --checkpoint_frequency 50000 \
        --eval_episodes 50 \
        --resume_path "${RESUME_PATH}" \
        --opponent_mode "curriculum" \
        --curriculum "${CURRICULUM}"

echo DONE!

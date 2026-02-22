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
                                    --timesteps 1000000 \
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
echo DONE
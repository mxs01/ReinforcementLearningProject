#!/bin/bash

####
#a) Define slurm job parameters
####

#SBATCH --job-name=RLFinalProject

#SBATCH --mail-user=selina.mail@student.uni-tuebingen.de
#SBATCH	--mail-type=ALL


#resources:

#SBATCH --cpus-per-task=4
# the job can use and see 4 CPUs (from max 24).

#SBATCH --partition=week
# the slurm partition the job is queued to.

#SBATCH --mem-per-cpu=3G
# the job will need 12GB of memory equally distributed on 4 cpus.  (251GB are available in total on one node)

#SBATCH --gres=gpu:1
#the job can use and see 1 GPUs (4 GPUs are available in total on one node)

#SBATCH --time=6-23:59:59
# the maximum time the scripts needs to run
# "minutes:seconds", "hours:minutes:seconds", "days-hours", "days-hours:minutes" and "days-hours:minutes:seconds"



#SBATCH --error=job.%J.err
# write the error output to job.*jobID*.err

#SBATCH --output=job.%J.out
# write the standard output to job.*jobID*.out

####
#b) Env variables for W&B
####
source ~/.bashrc
export WANDB_MODE="run"
export WANDB_DIR="./wandb_logs"
mkdir -p $WANDB_DIR

VENV_PYTHON="./venv/bin/python3"
export PYTHONPATH=$PYTHONPATH:.

if [ -z "${WANDB_API_KEY:-}" ]; then
    echo "Error: WANDB_API_KEY is not set" >&2
    exit 1
fi

####
#c) Execute your file.
####
singularity exec --nv --env WANDB_API_KEY=$WANDB_API_KEY --env WANDB_MODE=$WANDB_MODE --env WANDB_DIR=$WANDB_DIR rl_project.simg $VENV_PYTHON src/train_league.py --no_display \
                                    --timesteps 10000000 \
                                    --batch_size 256 \
                                    --policy_lr 0.0001 \
                                    --critic_lr 0.0003 \
                                    --tau 0.002 \
                                    --gamma 0.99 \
                                    --warmup_steps 25000 \
                                    --eval_frequency 5000 \
                                    --action_repeats 2 \
                                    --opponent_pool_size 12 \
                                    --checkpoint_frequency 50000 \
                                    --main_agent_snapshot_frequency 200 \
                                    --enable_main_exploiter \
                                    --agent_mode TD3 \
                                    --update_frequency 2 \
                                    --noise_clip 0.5 \
                                    --policy_noise 0.2 \
                                    --exploration_noise 0.1 \

echo DONE!

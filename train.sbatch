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

#SBATCH --partition=day
# the slurm partition the job is queued to.

#SBATCH --mem-per-cpu=3G
# the job will need 12GB of memory equally distributed on 4 cpus.  (251GB are available in total on one node)

#SBATCH --gres=gpu:1
#the job can use and see 1 GPUs (4 GPUs are available in total on one node)

#SBATCH --time=12:00:00
# the maximum time the scripts needs to run
# "minutes:seconds", "hours:minutes:seconds", "days-hours", "days-hours:minutes" and "days-hours:minutes:seconds"



#SBATCH --error=tcml_runs/job.%J.err
# write the error output to job.*jobID*.err

#SBATCH --output=tcml_runs/job.%J.out
# write the standard output to job.*jobID*.out

####
#b) Env variables for W&B
####
source ~/.bashrc
export WANDB_MODE="run"
export WANDB_DIR="./wandb_logs"
mkdir -p $WANDB_DIR

VENV_PYTHON="./venv/bin/python3"

####
#c) Execute your file.
####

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


singularity exec --nv --env-file .env rl_project.simg python3 src/train.py
#singularity exec --nv --env WANDB_API_KEY=$WANDB_API_KEY --env WANDB_MODE=$WANDB_MODE --env WANDB_DIR=$WANDB_DIR rl_project.simg $VENV_PYTHON src/train.py

echo DONE!

#!/bin/bash

####
#a) Define slurm job parameters
####

#SBATCH --job-name=RLFinalProject

#SBATCH --mail-user=maximilian-schnitt.schnitt@student.uni-tuebingen.de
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

#SBATCH --time=23:59:59
# the maximum time the scripts needs to run
# "minutes:seconds", "hours:minutes:seconds", "days-hours", "days-hours:minutes" and "days-hours:minutes:seconds"



#SBATCH --error=tcml_evals/job.%J.err
# write the error output to job.*jobID*.err

#SBATCH --output=tcml_evals/job.%J.out
# write the standard output to job.*jobID*.out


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

project_dir="$HOME/documents/ReinforcementLearningProject"

cd "$project_dir"

# Configuration
RUN_PATH="reinforcement_learningws25/HockeyRLAgent/SAC_main_agent-jrj2dg03.pth:v2185" # <-- Run ID restored
TAG="v2185" 
AGENT_FILENAME="SAC_main_agent-jrj2dg03.pth" # <-- Exact W&B Artifact Name
APPLY_CUSTOM_OPPONENT=false  # In Bash, this is just a string "true"
OPPONENT_FILE_NAME="SAC.pth"

echo "RUN PATH: $RUN_PATH"
echo "TAG: $TAG"
echo "AGENT FILENAME: $AGENT_FILENAME"


# Correct Bash If-Statement
if [ "$APPLY_CUSTOM_OPPONENT" = true ]; then
    echo "Running with custom opponent: $OPPONENT_FILE_NAME"
    singularity exec --nv --env-file .env \
        -B "$project_dir":/workspace \
        --pwd /workspace \
        rl_project.simg \
        python3 /workspace/src/eval_checkpoint_2.py \
            --run_path "$RUN_PATH" \
            --tag "$TAG" \
            --agent_filename "$AGENT_FILENAME" \
            --no_display \
            --opponent_model_filename "$OPPONENT_FILE_NAME" \
            --apply_custom_opponent 
else
    echo "Running without custom opponent"
    singularity exec --nv --env-file .env \
        -B "$project_dir":/workspace \
        --pwd /workspace \
        rl_project.simg \
        python3 /workspace/src/eval_checkpoint_2.py \
            --run_path "$RUN_PATH" \
            --tag "$TAG" \
            --agent_filename "$AGENT_FILENAME" \
            --no_display
fi

echo "DONE!"

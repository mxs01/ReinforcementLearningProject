#!/bin/bash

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

project_dir="$HOME/Documents/ReinforcementLearningProject"

cd "$project_dir"

mkdir -p logs/eval_logs

# Configuration
RUN_PATH="reinforcement_learningws25/HockeyRLAgent/DISTRIBUTIONAL_SAC_main_agent-93yrfdj4.pth:v62" # <-- Run ID restored
TAG="v62" 
AGENT_FILENAME="DISTRIBUTIONAL_SAC_main_agent-93yrfdj4.pth" # <-- Exact W&B Artifact Name
APPLY_CUSTOM_OPPONENT=false  # In Bash, this is just a string "true"
OPPONENT_FILE_NAME="SAC.pth"

echo "RUN PATH: $RUN_PATH"
echo "TAG: $TAG"
echo "AGENT FILENAME: $AGENT_FILENAME"


# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate rl_project


echo "Running without custom opponent"
python src/eval_checkpoint_2.py \
        --run_path "$RUN_PATH" \
        --tag "$TAG" \
        --agent_filename "$AGENT_FILENAME" 

echo "DONE!"

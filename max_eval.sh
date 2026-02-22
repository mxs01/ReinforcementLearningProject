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

project_dir="$HOME/Dokumente/ReinforcementLearningProject"

cd "$project_dir"

mkdir -p logs/eval_logs

# Configuration
RUN_PATH="reinforcement_learningws25/HockeyRLAgent/SAC_main_agent-q6445qyn.pth:v40" # <-- Run ID restored
TAG="v40" 
AGENT_FILENAME="SAC_main_agent-q6445qyn.pth" # <-- Exact W&B Artifact Name
APPLY_CUSTOM_OPPONENT=false  # In Bash, this is just a string "true"
OPPONENT_FILE_NAME="SAC.pth"

echo "RUN PATH: $RUN_PATH"
echo "TAG: $TAG"
echo "AGENT FILENAME: $AGENT_FILENAME"


# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate rl_project

if [ "$APPLY_CUSTOM_OPPONENT" = true ]; then
    echo "Running with custom opponent: $OPPONENT_FILE_NAME"
    python3 src/eval_checkpoint_2.py \
        --run_path "$RUN_PATH" \
        --tag "$TAG" \
        --agent_filename "$AGENT_FILENAME" \
        --no_display \
        --opponent_model_filename "$OPPONENT_FILE_NAME" \
        --apply_custom_opponent
else
    echo "Running without custom opponent"
    python3 src/eval_checkpoint_2.py \
        --run_path "$RUN_PATH" \
        --tag "$TAG" \
        --agent_filename "$AGENT_FILENAME" \
        --no_display
fi

echo "DONE!"

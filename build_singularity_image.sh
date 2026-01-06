#!/bin/bash


source .env
echo "Building Singularity image for Reinforcement Learning Project..."
# sudo singularity build rl_project.sif container/container.def
singularity exec --env-file .env container/container.simg python3 src/train.py
echo "Build complete: rl_project.sif"
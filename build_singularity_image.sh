#!/bin/bash


set -euo pipefail

if [ -f .env ]; then
    source .env
else
    echo "Error: .env file not found" >&2
    exit 1
fi


source .env
echo "Building Singularity image for Reinforcement Learning Project..."

singularity build --fakeroot rl_project.simg container/container.def

echo "Build successful"

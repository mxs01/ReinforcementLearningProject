#!/bin/bash

echo "Building Singularity image for Reinforcement Learning Project..."

singularity build --fakeroot rl_project.simg container/container.def

echo "Build successful"

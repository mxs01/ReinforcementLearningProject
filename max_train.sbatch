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

#SBATCH --partition=week
# the slurm partition the job is queued to.

#SBATCH --mem-per-cpu=3G
# the job will need 12GB of memory equally distributed on 4 cpus.  (251GB are available in total on one node)

#SBATCH --gres=gpu:1
#the job can use and see 1 GPUs (4 GPUs are available in total on one node)

#SBATCH --time=6-23:59:59
# the maximum time the scripts needs to run
# "minutes:seconds", "hours:minutes:seconds", "days-hours", "days-hours:minutes" and "days-hours:minutes:seconds"



#SBATCH --error=tcml_runs/job.%J.err
# write the error output to job.*jobID*.err

#SBATCH --output=tcml_runs/job.%J.out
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

project_dir="/mnt/beegfs/home/stud256/documents/ReinforcementLearningProject"

cd "$project_dir"

singularity exec --nv --env-file .env \
                                -B "$project_dir":/workspace \
                                --pwd /workspace \
                                rl_project.simg \
                                python3 /workspace/src/train_checkpoint_3.py --no_display \
                                    --timesteps 4000000 \
                                    --batch_size 256 \
                                    --policy_lr 0.003 \
                                    --critic_lr 0.003 \
                                    --tau 0.005 \
                                    --gamma 0.97 \
                                    --warmup_steps 10000 \
                                    --update_frequency 300 \
                                    --eval_frequency 5000 \
                                    --action_repeats 2 \
                                    --agent_mode SAC \
                                    --opponent_model_filename TD3.pth \
                                    --checkpoint_frequency 20000 \
                                    --apply_custom_opponent\
                                    --train_from_checkpoint\
                                    --load_model_path /home/stud256/documents/ReinforcementLearningProject/src/opponents/models/SAC.pth


# singularity exec --nv --env-file .env rl_project.simg python3 src/train_checkpoint_2.py --no_display \
#                                                                             --timesteps 4000000 \
#                                                                             --batch_size 256 \
#                                                                             --policy_lr 0.003 \
#                                                                             --critic_lr 0.003 \
#                                                                             --tau 0.005 \
#                                                                             --gamma 0.97 \
#                                                                             --warmup_steps 10000 \
#                                                                             --update_frequency 300 \
#                                                                             --action_repeats 2 \
#                                                                             --agent_mode SAC \
#                                                                             --opponent_model_filename TD3.pth \
#                                                                             --apply_custom_opponent

echo DONE!

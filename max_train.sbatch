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

project_dir="$HOME/documents/ReinforcementLearningProject"

cd "$project_dir"

# singularity exec --nv --env-file .env \
#                                 -B "$project_dir":/workspace \
#                                 --pwd /workspace \
#                                 rl_project.simg \
#                                 python3 /workspace/src/train_checkpoint_3.py --no_display \
#                                     --timesteps 4000000 \
#                                     --batch_size 256 \
#                                     --policy_lr 0.0003 \
#                                     --critic_lr 0.0003 \
#                                     --tau 0.002 \
#                                     --gamma 0.99 \
#                                     --warmup_steps 10000 \
#                                     --update_frequency 1 \
#                                     --eval_frequency 10000 \
#                                     --action_repeats 2 \
#                                     --agent_mode SAC \
#                                     --checkpoint_frequency 50000 \
#                                     --train_from_checkpoint \
#                                     --load_model_path src/opponents/models/SAC.pth

echo "Distributional SAC with risk-seeking power distortion (eta=1.2, 64 quantiles, gamma=0.99, scheduled over 4M steps)"

singularity exec --nv --env-file .env \
                                -B "$project_dir":/workspace \
                                --pwd /workspace \
                                rl_project.simg \
                                python3 /workspace/src/train_league.py --no_display \
                                    --timesteps 10000000 \
                                    --batch_size 256 \
                                    --policy_lr 0.0003 \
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
                                    --agent_mode DISTRIBUTIONAL_SAC \
                                    --num_quantiles 64 \
                                    --risk_distortion power \
                                    --risk_param 1.2 \
                                    --risk_schedule \
                                    --risk_schedule_steps 4000000

echo DONE!

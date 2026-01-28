#!/bin/bash

set -euo pipefail

echo "Launch Agent on competition server"

if [ ! -f .env ]; then
    echo "Error: .env file not found" >&2
    exit 1
fi

source .env

MODEL_FILENAME="SAC_selfplay"

echo "Using model filename: $MODEL_FILENAME"

if [ -z "$COMPRL_SERVER_URL" ] || [ -z "$COMPRL_SERVER_PORT" ] || [ -z "$COMPRL_ACCESS_TOKEN" ]; then
	echo "Error: One or more required environment variables are not set."
	echo "Please ensure COMPRL_SERVER_URL, COMPRL_SERVER_PORT, and COMPRL_ACCESS_TOKEN are defined in the .env file."
	exit 1
fi


singularity exec --nv rl_project.simg python3 src/compete.py 
					--server_url $COMPRL_SERVER_URL \
					--server_port $COMPRL_SERVER_PORT \
					--access_token $COMPRL_ACCESS_TOKEN \
					--args \
					--model_filename "$MODEL_FILENAME"


echo "Agent competition script stopped...."
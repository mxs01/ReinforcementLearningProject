#!/bin/bash
# ==============================================================================
# COMPETITION AUTOSTART WATCHDOG
# ==============================================================================

# --- Configuration ---
THRESHOLD_TIME_WINDOW=600  
THRESHOLD=10               
MODEL_FILENAME="DISTRIBUTIONAL_SAC_main_agent-93yrfdj4.pth"
MODEL_DIR="./competition"
LOG_FILE="logs/DISTRIBUTIONAL_SAC_main_agent-93yrfdj4.log"

source .env

mkdir -p "logs/competition"

# --- Create Log File if it doesn't exist ---
if [ ! -f "${LOG_FILE}" ]; then
    echo "Creating log file: ${LOG_FILE}"
    touch "${LOG_FILE}"
fi

# --- 1. Load Environment Variables ---
# if [ -d "venv" ]; then
#     echo "[$(date +'%T')] Loading virtual env..."
#     source venv/bin/activate
# else
#     echo "Error: venv directory not found."
#     exit 1
# fi

if [ -z "$CONDA_PREFIX" ] && [ -z "$VIRTUAL_ENV" ]; then
    echo "[$(date +'%T')] ERROR: No virtual environment (Conda or Venv) detected!"
    echo "Please run 'conda activate rl_project' before running this script."
    exit 1
fi

# Show which one we found
ACTIVE_ENV="${CONDA_PREFIX:-$VIRTUAL_ENV}"
echo "[$(date +'%T')] Using active environment: $ACTIVE_ENV"

# --- 2. Validation (Matching your .env: COMPRL_ACCESS_TOKEN) ---
if [ -z "${COMPRL_SERVER_URL:-}" ] || [ -z "${COMPRL_SERVER_PORT:-}" ] || [ -z "${COMPRL_ACCESS_TOKEN:-}" ]; then
    echo "Error: Required vars missing in .env."
    echo "Check COMPRL_SERVER_URL, COMPRL_SERVER_PORT, and COMPRL_ACCESS_TOKEN."
    exit 1
fi

termination_times=()

echo "Watchdog active. Logging to $LOG_FILE"
echo "Starting model: $MODEL_FILENAME"

while true; do
    echo "#################################################"
    echo "#           Launching Agent Process             #"
    echo "#################################################"
    echo "Timestamp: $(date)" | tee -a "$LOG_FILE"

    # --- 3. Direct Python Execution ---
    # We pass the TOKEN specifically to the --token flag for launch_client
    python3 src/compete.py \
        --server-url "$COMPRL_SERVER_URL" \
        --server-port "$COMPRL_SERVER_PORT" \
        --token "$COMPRL_ACCESS_TOKEN_TEAM" \
        --args \
        --path_downloaded_models_dir "$MODEL_DIR" \
        --model_filename "$MODEL_FILENAME" 2>&1 | tee -a "$LOG_FILE"

    # --- 4. Crash Handling ---
    current_time=$(date +%s)
    termination_times+=("$current_time")

    # Filter out old timestamps
    new_times=()
    for t in "${termination_times[@]}"; do
        if (( current_time - t <= THRESHOLD_TIME_WINDOW )); then
            new_times+=("$t")
        fi
    done
    termination_times=("${new_times[@]}")

    if (( ${#termination_times[@]} > THRESHOLD )); then
        echo -e "\nCRITICAL: Too many crashes (${#termination_times[@]}) in 10 minutes." | tee -a "$LOG_FILE"
        exit 1
    fi

    echo -e "\n[$(date +'%T')] Disconnected. Restarting in 20s..." | tee -a "$LOG_FILE"
    sleep 20
done
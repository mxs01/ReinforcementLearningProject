import os


GYM_ENV = "Hockey-One-v0"

ARTIFACT_NAME = "agent"

################################ Model Specific Constants ################################
AVAILABLE_AGENTS = ["SAC"]

##########################################################################################

################################ Replay Buffer Constants #################################
AVAILABLE_REPLAY_BUFFERS = ["STANDARD", "PRIORITIZED"]

##########################################################################################

################################# Logging Constants ######################################
LOG_DIR = os.path.join("logs")
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

AVAILABLE_LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

LOGGING_FORMAT = "%(asctime)s | %(funcName)s:%(lineno)d | %(levelname)s | %(message)s"
LOGGING_DATEFMT = "%Y-%m-%d %H:%M:%S"


##########################################################################################

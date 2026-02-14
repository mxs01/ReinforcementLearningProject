"""
@fileoverview: This file contains gloabl constants used across the project.
"""

import os
from pathlib import Path
from typing import Literal
import numpy as np

################################ PATH CONSTANTS ################################################
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOGS_DIR = os.path.join(BASE_DIR, "logs")
OPPONENTS_DIR = os.path.join(BASE_DIR, "src", "opponents")
OPPONENTS_MODEL_DIR = os.path.join(OPPONENTS_DIR, "models")

DOWNLOADED_MODELS_DIR = os.path.join(BASE_DIR, "downloaded_models")
COMPETITION_DIR = os.path.join(BASE_DIR, "competition")

# Create directories if they don't exist
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(DOWNLOADED_MODELS_DIR, exist_ok=True)
os.makedirs(OPPONENTS_MODEL_DIR, exist_ok=True)
os.makedirs(COMPETITION_DIR, exist_ok=True)

################################ W&B Constants ###########################################
# online: sync to cloud
# offline: log to disk only
# disabled: no logging
# shared: for use in shared environments like Colab -> don't use this
ENABLE_WANDB_LOGGING: Literal["online",
                              "offline", "disabled", "shared"] = "online"
ARTIFACT_NAME = "agent"
################################ DON'T CHANGE THESE ######################################
ENTITY_NAME = "reinforcement_learningws25"
PROJECT_NAME = "HockeyRLAgent"
CHECKPOINT1_NAME = "HockeyRLAgent"
##########################################################################################

##########################################################################################


################################ Model Specific Constants ################################
AVAILABLE_AGENTS = ["TD3", "SAC", "TD3_BC_PPO_LOSS", "PL_TD3", "A_TD3"]


##########################################################################################

################################ Replay Buffer Constants #################################
AVAILABLE_REPLAY_BUFFERS = ["STANDARD", "PRIORITIZED", "PRIORITIZED_LOGS", "PER"]

##########################################################################################

################################# Logging Constants ######################################
LOG_DIR = os.path.join("logs")
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

AVAILABLE_LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

LOGGING_FORMAT = "%(asctime)s | %(funcName)s:%(lineno)d | %(levelname)s | %(message)s"
LOGGING_DATEFMT = "%Y-%m-%d %H:%M:%S"


##########################################################################################

################################ Training Constants ######################################
SEEDS_DIR = Path(BASE_DIR) / "src/utils/seeds"
SEEDS_DIR.mkdir(parents=True, exist_ok=True)


# TRAINING_SEEDS = [
#     1110998701,
#     1229511706,
#     3777166792,
#     1332450781,
#     3245496890,
#     3292008989,
#     3407903758,
#     3839932303,
#     831471439,
#     3252097056,
#     985427104,
#     4236340815,
#     681136291,
#     2792575997,
#     3185374687,
# ]

TRAINING_SEEDS = np.loadtxt(
    SEEDS_DIR / "evaluation_seeds_training.txt", dtype=np.uint32).astype(np.uint32).tolist()
##########################################################################################

################################ Evaluation Constants ######################################
# EVALUATION_SEEDS = [
#     3474334947,
#     272922733,
#     1650898021,
#     2450125387,
#     4071756290,
#     4096111308,
#     3678343697,
#     518772181,
#     4285987557,
#     1829552843,
#     952444231,
#     601096078,
#     230880082,
#     3402163651,
#     4209585050,
#     3386295949,
#     1511168678,
#     3545972556,
#     2315729300,
#     1928207749,
#     2369783433,
#     1960701414,
#     598396320,
#     1877056216,
#     3480129712,
#     583476288,
#     1522477334,
#     983259471,
#     2031206003,
#     3896206028,
#     144711430,
#     2350989672,
#     3183281230,
#     2457985568,
#     2917608387,
#     599492719,
#     3453571128,
#     3294511018,
#     3120827191,
#     2172298585,
#     2739207546,
#     4280830961,
#     305779554,
#     3478481211,
#     2694790178,
#     2757540680,
#     155692153,
#     2726960399,
#     2247075855,
#     330123224,
#     546706113,
#     2779932410,
#     678330401,
#     825790953,
#     1108219845,
#     3800636780,
#     3707645645,
#     3824991870,
#     4077044834,
#     201617668,
#     2233030663,
#     1066044436,
#     1886569061,
#     2040611925,
#     4276507732,
#     693343755,
#     1369189625,
#     644018978,
#     1150231792,
#     3509689190,
#     2710827698,
#     1853674567,
#     2851141836,
#     4121443156,
#     1342262548,
#     3163643661,
#     1296149519,
#     2816657192,
#     4139350744,
#     599414989,
#     3090290355,
#     3238696195,
#     439046435,
#     4041533353,
#     712839553,
#     1359617448,
#     2663413302,
#     2325992324,
#     2884944184,
#     2650167098,
#     3877760851,
#     3003282138,
#     1714952874,
#     3285497892,
#     327750875,
#     4016496390,
#     360055354,
#     1383014859,
#     3855447891,
#     3606838437,
# ]
EVALUATION_SEEDS = np.loadtxt(
    SEEDS_DIR / "evaluation_seeds.txt", dtype=np.uint32).astype(np.uint32).tolist()


if __name__ == "__main__":
    print("Constants module executed directly.")
    print(len(TRAINING_SEEDS))

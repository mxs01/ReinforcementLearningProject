from pathlib import Path
import numpy as np


SEEDS_DIR = Path("seeds")
SEEDS_DIR.mkdir(parents=True, exist_ok=True)
SEEDS_FILENAME = "evaluation_seeds_1.5k.txt"

seeds = np.random.default_rng(2792575997).integers(
    low=0, high=2**32, size=1500, dtype=np.uint32)

print(seeds)

np.savetxt(SEEDS_DIR / SEEDS_FILENAME, seeds, fmt="%d")

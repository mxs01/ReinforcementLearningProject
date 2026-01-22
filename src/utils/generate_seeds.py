from pathlib import Path
import numpy as np


SEEDS_DIR = Path("src/utils/seeds")
SEEDS_DIR.mkdir(parents=True, exist_ok=True)
SEEDS_FILENAME = "evaluation_seeds.txt"

seeds = np.random.default_rng(2792575997).integers(low=0, high=2**32, size=20000, dtype=np.uint32)

print(seeds)

np.savetxt(SEEDS_DIR / SEEDS_FILENAME, seeds, fmt="%d")

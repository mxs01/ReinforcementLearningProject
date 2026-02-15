import pandas as pd
import wandb
import pyperclip

api = wandb.Api()
run = api.run("/reinforcement_learningws25/HockeyRLAgent/runs/mwf3uscu")

history = run.history()
df = pd.DataFrame(history)
pyperclip.copy(df.to_csv(index=False))


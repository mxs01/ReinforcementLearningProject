import pandas as pd
import wandb
import pyperclip

api = wandb.Api()
run = api.run("/reinforcement_learningws25/HockeyRLAgent/runs/wzcdhgi1")

history = run.history()
df = pd.DataFrame(history)
pyperclip.copy(df.to_csv(index=False))


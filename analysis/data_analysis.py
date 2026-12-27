import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv(str(cfg.DATA_DIR / 'tracking_data.csv'))

# Basic dataset information
print("First five records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nUnique player IDs:")
print(df["Player_ID"].nunique())

print("\nUnique tracking IDs per team:")
print(df.groupby("Team")["Player_ID"].nunique())

print("\nAverage detection confidence:")
print(df["Confidence"].mean())

# Count observations per player
print("\nObservations per player:")
print(df["Player_ID"].value_counts())

# Visualize tracking observations
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Player_ID",
    hue="Team",
    palette={
        "Burgundy": "#800020",
        "Blue": "#0095D9"
    }
)

plt.title("Tracking Observations per Player ID")
plt.xlabel("Player ID")
plt.ylabel("Number of Observations")
plt.tight_layout()
plt.show()

import numpy as np
import pandas as pd

# Reproducible simulation
rng = np.random.default_rng(42)

# Load original baseline dataset
df = pd.read_csv("data/bank_marketing.csv")
df_new = df.copy()

# 1. Age: small realistic changes, bounded to 18-95
age_change = rng.integers(-2, 4, size=len(df_new))
df_new["age"] = np.clip(
    df_new["age"] + age_change, 18, 95
)

# 2. Balance: moderate percentage-based changes
balance_scale = rng.uniform(0.95, 1.10, size=len(df_new))
df_new["balance"] = np.round(
    df_new["balance"] * balance_scale
).astype(int)

# 3. Day: preserve valid calendar-day range
day_change = rng.integers(-2, 3, size=len(df_new))
df_new["day"] = np.clip(
    df_new["day"] + day_change, 1, 31
)

# 4. Duration: moderate increase, nonnegative
duration_scale = rng.uniform(1.00, 1.15, size=len(df_new))
df_new["duration"] = np.round(
    df_new["duration"] * duration_scale
).astype(int)

# 5. Pdays: preserve -1 as the no-previous-contact indicator
has_previous_contact = df_new["pdays"] != -1

pdays_change = rng.integers(0, 31, size=len(df_new))

df_new.loc[has_previous_contact, "pdays"] = (
    df_new.loc[has_previous_contact, "pdays"]
    + pdays_change[has_previous_contact]
)

# 6. Previous: small nonnegative integer increase
previous_change = rng.choice(
    [0, 1, 2],
    size=len(df_new),
    p=[0.90, 0.09, 0.01]
)

df_new["previous"] = (
    df_new["previous"] + previous_change
).clip(lower=0)

# Save to a NEW file. Existing datasets remain untouched.
output_path = "data/bank_marketing_moderate_drift.csv"
df_new.to_csv(output_path, index=False)

print("Moderate drift dataset generated.")
print("Saved to:", output_path)
print("Dataset shape:", df_new.shape)

print("\nFeature mean comparison:")
for feature in [
    "age", "balance", "day",
    "duration", "pdays", "previous"
]:
    print(
        f"{feature}: "
        f"{df[feature].mean():.2f} -> "
        f"{df_new[feature].mean():.2f}"
    )

print("\nTarget distribution preserved:")
print(df["deposit"].value_counts(normalize=True))
print(df_new["deposit"].value_counts(normalize=True))

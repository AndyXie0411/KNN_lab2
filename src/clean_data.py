import pandas as pd
import numpy as np

#raw data
df = pd.read_csv(
    "data/cc_institution_details.csv",
    encoding="cp1252"
)

# Replace 'NULL' with NaN
df.replace("NULL", np.nan, inplace=True)

# Convert HBCU column to binary
if "hbcu" in df.columns:
    df["hbcu"] = df["hbcu"].apply(lambda x: 1 if x == "X" else 0)

# Convert categorical columns
for col in ["level", "control"]:
    if col in df.columns:
        df[col] = df[col].astype("category")

# Drop rows with missing values
df.dropna(inplace=True)

# Save cleaned data
df.to_csv("data/cleaned_cc_institution_details.csv", index=False)

print("✅ Cleaned data saved.")
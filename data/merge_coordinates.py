import pandas as pd

df = pd.read_csv("HRDataset.csv")

# zip_df = pd.read_csv("us-zips.csv")
zip_df = pd.read_csv("us-zips.csv", low_memory=False)

# Make ZIP codes consistent strings
df["Zip"] = (
    df["Zip"]
    .astype(str)
    .str.replace(".0", "", regex=False)
    .str.zfill(5)
)

zip_df["zip_code"] = zip_df["zip_code"].astype(str).str.zfill(5)

# Merge coordinates
df = df.merge(
    zip_df[["zip_code", "latitude", "longitude"]],
    left_on="Zip",
    right_on="zip_code",
    how="left"
)

# Remove rows without coordinates
map_df = df.dropna(subset=["latitude", "longitude"])

df.to_csv("HRDataset_coordinates.csv", index=False)


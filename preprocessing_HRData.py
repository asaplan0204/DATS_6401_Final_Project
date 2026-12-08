
#%%
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
import joblib

# Loading the data
#%%
df = pd.read_csv("HRDataset_coordinates.csv")

# Filtering out termination for cause records
#%%
df = df[
    (df["EmploymentStatus"] == "Active") |
    (df["EmploymentStatus"] == "Voluntarily Terminated")
].copy()

# Splitting the data into train, test and validation sets
#%%
random_seed = 42

df_train, df_test = train_test_split(
    df,
    train_size=0.8,
    random_state=random_seed,
    stratify=df["EmploymentStatus"]
)

df_train, df_val = train_test_split(
    df_train,
    train_size=0.75,
    random_state=random_seed,
    stratify=df_train["EmploymentStatus"]
)

df_train = df_train.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)
df_test = df_test.reset_index(drop=True)

# Target variable
#%%
target = "EmploymentStatus"

# Selecting predictors and target
#%%
columns_to_keep = [
    "Sex",
    "MaritalDesc",
    "RaceDesc",
    "Salary",
    "Department",
    "Position",
    "PerformanceScore",
    "DaysLateLast30",
    "Absences",
    "EmploymentStatus"
]

df_train = df_train[columns_to_keep].copy()
df_val = df_val[columns_to_keep].copy()
df_test = df_test[columns_to_keep].copy()

# Checking missing values
#%%
print("Train missing values:\n", df_train.isnull().sum())
print("Validation missing values:\n", df_val.isnull().sum())
print("Test missing values:\n", df_test.isnull().sum())

# Removing missing values
#%%
df_train = df_train.dropna().reset_index(drop=True)
df_val = df_val.dropna().reset_index(drop=True)
df_test = df_test.dropna().reset_index(drop=True)

# Defining features
#%%
numeric_features = [
    "Salary",
    "DaysLateLast30",
    "Absences"
]

categorical_features = [
    "Sex",
    "MaritalDesc",
    "RaceDesc",
    "Department",
    "Position",
    "PerformanceScore"
]

# Encoding categorical predictors
#%%
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False,
    drop="first"
)

X_train_cat = encoder.fit_transform(
    df_train[categorical_features]
)

X_val_cat = encoder.transform(
    df_val[categorical_features]
)

X_test_cat = encoder.transform(
    df_test[categorical_features]
)

# Encoding target
#%%
target_encoder = LabelEncoder()

y_train = target_encoder.fit_transform(df_train[target])
y_val = target_encoder.transform(df_val[target])
y_test = target_encoder.transform(df_test[target])

print("Target classes:", target_encoder.classes_)

# Extracting numerical predictors
#%%
X_train_num = df_train[numeric_features].to_numpy()
X_val_num = df_val[numeric_features].to_numpy()
X_test_num = df_test[numeric_features].to_numpy()

# Scaling numerical predictors
#%%
x_scaler = StandardScaler()

X_train_num = x_scaler.fit_transform(X_train_num)
X_val_num = x_scaler.transform(X_val_num)
X_test_num = x_scaler.transform(X_test_num)

# Combining numerical and categorical predictors
#%%
X_train = np.hstack([X_train_num, X_train_cat])
X_val = np.hstack([X_val_num, X_val_cat])
X_test = np.hstack([X_test_num, X_test_cat])

# Checking shapes
#%%
print("X_train:", X_train.shape, "y_train:", y_train.shape)
print("X_val:", X_val.shape, "y_val:", y_val.shape)
print("X_test:", X_test.shape, "y_test:", y_test.shape)

# Checking target distribution
#%%
print("Training target distribution:")
print(pd.Series(y_train).value_counts())

print("\nValidation target distribution:")
print(pd.Series(y_val).value_counts())

print("\nTest target distribution:")
print(pd.Series(y_test).value_counts())

# Saving preprocessed splits
#%%
np.savez(
    "employment_preprocessed_splits.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test
)

# Saving preprocessing objects
#%%
preprocessing_objects = {
    "encoder": encoder,
    "target_encoder": target_encoder,
    "x_scaler": x_scaler,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features
}

joblib.dump(
    preprocessing_objects,
    "employment_preprocessing_objects.pkl"
)


#%%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

data = np.load("employment_preprocessed_splits.npz")

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]

y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

# Number of trees to evaluate
#%%
n_estimators_range = [1, 5, 10, 25, 50, 75, 100, 150, 200, 300, 500]

train_accuracy = []
val_accuracy = []

train_precision = []
val_precision = []

train_recall = []
val_recall = []

train_f1 = []
val_f1 = []

train_auc = []
val_auc = []

# Initialize Random Forest Classifier
#%%
rf = RandomForestClassifier(
    n_estimators=1,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    warm_start=True,
    n_jobs=-1
)

# Train models with different numbers of trees
#%%
for n in n_estimators_range:

    rf.set_params(n_estimators=n)
    rf.fit(X_train, y_train.ravel())

    # Predictions
    y_train_pred = rf.predict(X_train)
    y_val_pred = rf.predict(X_val)

    # Predicted probabilities for ROC-AUC
    y_train_prob = rf.predict_proba(X_train)[:, 1]
    y_val_prob = rf.predict_proba(X_val)[:, 1]

    # Accuracy
    train_accuracy.append(
        accuracy_score(y_train, y_train_pred)
    )
    val_accuracy.append(
        accuracy_score(y_val, y_val_pred)
    )

    # Precision
    train_precision.append(
        precision_score(y_train, y_train_pred, zero_division=0)
    )
    val_precision.append(
        precision_score(y_val, y_val_pred, zero_division=0)
    )

    # Recall
    train_recall.append(
        recall_score(y_train, y_train_pred, zero_division=0)
    )
    val_recall.append(
        recall_score(y_val, y_val_pred, zero_division=0)
    )

    # F1-score
    train_f1.append(
        f1_score(y_train, y_train_pred, zero_division=0)
    )
    val_f1.append(
        f1_score(y_val, y_val_pred, zero_division=0)
    )

    # ROC-AUC
    train_auc.append(
        roc_auc_score(y_train, y_train_prob)
    )
    val_auc.append(
        roc_auc_score(y_val, y_val_prob)
    )


# Print results and save to dataframe
#%%
model_results = pd.DataFrame(columns=[
    "Model",
    "Train Accuracy",
    "Validation Accuracy",
    "Train Precision",
    "Validation Precision",
    "Train Recall",
    "Validation Recall",
    "Train F1",
    "Validation F1",
    "Train ROC-AUC",
    "Validation ROC-AUC"
])

for i, n in enumerate(n_estimators_range):

    print(f"\nNumber of Trees: {n}")

    print("Training Accuracy:", train_accuracy[i])
    print("Validation Accuracy:", val_accuracy[i])

    print("Training Precision:", train_precision[i])
    print("Validation Precision:", val_precision[i])

    print("Training Recall:", train_recall[i])
    print("Validation Recall:", val_recall[i])

    print("Training F1:", train_f1[i])
    print("Validation F1:", val_f1[i])

    print("Training ROC-AUC:", train_auc[i])
    print("Validation ROC-AUC:", val_auc[i])

    model_results.loc[len(model_results)] = [
        f"Random Forest ({n} Trees)",
        train_accuracy[i],
        val_accuracy[i],
        train_precision[i],
        val_precision[i],
        train_recall[i],
        val_recall[i],
        train_f1[i],
        val_f1[i],
        train_auc[i],
        val_auc[i]
    ]

model_results

#%%
model_results.to_csv(
    "hyperparameter_tuning_results.csv",
    index=False
)

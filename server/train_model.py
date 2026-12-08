
#%%
import numpy as np
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix
)

import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
#%%
# Load preprocessed arrays
# data = np.load("employment_preprocessed_splits.npz")
data = np.load(
    BASE_DIR / "employment_preprocessed_splits.npz"
)

preprocessing_objects = joblib.load(
    BASE_DIR / "employment_preprocessing_objects.pkl"
)

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

#%%
# Load preprocessing objects
preprocessing_objects = joblib.load(
    "employment_preprocessing_objects.pkl"
)

#%%
# Initialize final Random Forest Classifier
final_rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

#%%
# Train final model
final_rf.fit(
    X_train,
    y_train
)

#%%
# Evaluate on test dataset
y_test_pred = final_rf.predict(X_test)
y_test_prob = final_rf.predict_proba(X_test)[:, 1]

test_accuracy = accuracy_score(y_test, y_test_pred)

test_precision = precision_score(
    y_test, y_test_pred, zero_division=0
)

test_recall = recall_score(
    y_test, y_test_pred, zero_division=0
)

test_f1 = f1_score(
    y_test, y_test_pred, zero_division=0
)

test_auc = roc_auc_score(
    y_test, y_test_prob
)

#%%
# Print final test results
print("Random Forest Model (50 Tree)")
print("-----------------------------------")
print("Test Accuracy:", test_accuracy)
print("Test Precision:", test_precision)
print("Test Recall:", test_recall)
print("Test F1-Score:", test_f1)
print("Test ROC-AUC:", test_auc)

#%%
# Save trained model
# joblib.dump(
#     final_rf,
#     "employment_random_forest.pkl"
# )
joblib.dump(
    final_rf,
    BASE_DIR / "employment_random_forest.pkl"
)

#%%
# Save preprocessing objects
joblib.dump(
    preprocessing_objects,
    "employment_preprocessing_objects.pkl"
)

#%%
# Save test metrics
test_metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ],
    "Test Score": [
        test_accuracy,
        test_precision,
        test_recall,
        test_f1,
        test_auc
    ]
})

# test_metrics.to_csv(
#     "trained_model_results.csv",
#     index=False
# )
test_metrics.to_csv(
    BASE_DIR / "trained_model_results.csv",
    index=False
)

#%%
# Saving ROC curve
fpr, tpr, thresholds = roc_curve(
    y_test,
    y_test_prob
)

fig_roc = go.Figure()

fig_roc.add_trace(
    go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name=f"Random Forest (AUC = {test_auc:.3f})",
        line=dict(width=3)
    )
)

fig_roc.add_trace(
    go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(dash="dash", color="gray")
    )
)

fig_roc.update_layout(
    title="Random Forest ROC Curve",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate",
    xaxis=dict(range=[0, 1]),
    yaxis=dict(range=[0, 1]),
    height=500,
    template="plotly_white"
)

# fig_roc.write_html(
#     "employment_roc_curve.html"
# )
fig_roc.write_html(
    BASE_DIR / "employment_roc_curve.html"
)

print("ROC curve saved")

#%%
# Saving confusion matrix
cm = confusion_matrix(
    y_test,
    y_test_pred
)

fig_cm = go.Figure(
    data=go.Heatmap(
        z=cm,
        x=["Predicted Stay", "Predicted Leave"],
        y=["Actual Stay", "Actual Leave"],
        text=cm,
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=True
    )
)

fig_cm.update_layout(
    title="Random Forest Confusion Matrix",
    xaxis_title="Predicted Outcome",
    yaxis_title="Actual Outcome",
    height=500,
    template="plotly_white"
)

# fig_cm.write_html(
#     "employment_confusion_matrix.html"
# )
fig_cm.write_html(
    BASE_DIR / "employment_confusion_matrix.html"
)
print("Confusion matrix saved")

#%%
# Saving feature importance chart
feature_importance = final_rf.feature_importances_

numeric_feature_names = preprocessing_objects["numeric_features"]

categorical_feature_names = (
    preprocessing_objects["encoder"].get_feature_names_out(
        preprocessing_objects["categorical_features"]
    )
)

feature_names = (
    numeric_feature_names +
    list(categorical_feature_names)
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": feature_importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

top_features = importance_df.head(15)

fig_importance = px.bar(
    top_features,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 15 Random Forest Feature Importances",
    labels={
        "Importance": "Feature Importance",
        "Feature": "Predictor"
    },
    text="Importance"
)

fig_importance.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)

fig_importance.update_layout(
    yaxis={"categoryorder": "total ascending"},
    height=600,
    template="plotly_white"
)

# fig_importance.write_html(
#     "employment_feature_importance.html"
# )
fig_importance.write_html(
    BASE_DIR / "employment_feature_importance.html"
)

print("Feature importance chart saved")

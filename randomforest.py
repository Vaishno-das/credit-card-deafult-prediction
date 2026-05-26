# ============================================================
# Random Forest for Credit Card Default Prediction
# Metrics: Recall, ROC curve, Precision, Accuracy
# Graphs: ROC curve, Precision-Recall curve, Learning curve
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report
)

sns.set(style="whitegrid")

# ============================================================
# 1. Load Kaggle Dataset
# ============================================================

# Print available files in Kaggle
for dirname, _, filenames in os.walk("/kaggle/input"):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# Change this path to your dataset file
file_path = "/kaggle/input/your-dataset-name/your-file.csv"

df = pd.read_csv(file_path)

print(df.head())
print(df.shape)
print(df.columns)

# ============================================================
# 2. Select Target Column
# ============================================================
# Common target names for credit card default datasets:
# "default.payment.next.month", "default", "Default", "TARGET"

target_col = "default.payment.next.month"   # change if needed

# If your target column has another name, change it above.

X = df.drop(columns=[target_col])
y = df[target_col]

# Make sure target is 0 and 1
print("\nTarget distribution:")
print(y.value_counts())

# ============================================================
# 3. Train-Test Split
# ============================================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================================
# 4. Preprocessing
# ============================================================

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object", "category"]).columns

numeric_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ============================================================
# 5. Random Forest Model
# ============================================================

rf = RandomForestClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", rf)
    ]
)

# ============================================================
# 6. Hyperparameter Tuning for Best Recall
# ============================================================

param_grid = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__max_depth": [5, 10, 15, 20, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2", None],
    "model__bootstrap": [True, False]
}

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=30,
    scoring="recall",
    cv=5,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

search.fit(X_train, y_train)

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross Validation Recall:")
print(search.best_score_)

best_model = search.best_estimator_

# ============================================================
# 7. Predictions
# ============================================================

y_train_pred = best_model.predict(X_train)
y_valid_pred = best_model.predict(X_valid)

y_train_proba = best_model.predict_proba(X_train)[:, 1]
y_valid_proba = best_model.predict_proba(X_valid)[:, 1]

# ============================================================
# 8. Training and Validation Metrics
# ============================================================

def print_metrics(y_true, y_pred, y_proba, dataset_name):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)

    print(f"\n{dataset_name} Results")
    print("-" * 40)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")

print_metrics(y_train, y_train_pred, y_train_proba, "Training")
print_metrics(y_valid, y_valid_pred, y_valid_proba, "Validation")

print("\nClassification Report - Validation:")
print(classification_report(y_valid, y_valid_pred))

# ============================================================
# 9. Confusion Matrix
# ============================================================

cm = confusion_matrix(y_valid, y_valid_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Default", "Default"],
    yticklabels=["No Default", "Default"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Validation Data")
plt.show()

# ============================================================
# 10. ROC Curve
# ============================================================

fpr, tpr, thresholds = roc_curve(y_valid, y_valid_proba)
roc_auc = roc_auc_score(y_valid, y_valid_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"Random Forest ROC-AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate / Recall")
plt.title("ROC Curve - Validation Data")
plt.legend()
plt.show()

# ============================================================
# 11. Precision-Recall Curve
# ============================================================

precision, recall, pr_thresholds = precision_recall_curve(y_valid, y_valid_proba)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color="purple")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Validation Data")
plt.show()

# ============================================================
# 12. Threshold Tuning for Higher Recall
# ============================================================
# Default threshold is 0.5.
# Lowering threshold usually increases recall but decreases precision.

thresholds_to_test = np.arange(0.1, 0.9, 0.05)

results = []

for threshold in thresholds_to_test:
    y_pred_threshold = (y_valid_proba >= threshold).astype(int)

    acc = accuracy_score(y_valid, y_pred_threshold)
    prec = precision_score(y_valid, y_pred_threshold, zero_division=0)
    rec = recall_score(y_valid, y_pred_threshold)

    results.append({
        "Threshold": threshold,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec
    })

threshold_df = pd.DataFrame(results)

print("\nThreshold Tuning Results:")
print(threshold_df)

plt.figure(figsize=(10, 6))
plt.plot(threshold_df["Threshold"], threshold_df["Recall"], marker="o", label="Recall")
plt.plot(threshold_df["Threshold"], threshold_df["Precision"], marker="o", label="Precision")
plt.plot(threshold_df["Threshold"], threshold_df["Accuracy"], marker="o", label="Accuracy")
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Threshold vs Recall, Precision, Accuracy")
plt.legend()
plt.show()

# Choose best threshold for maximum recall
best_threshold = threshold_df.sort_values(
    by=["Recall", "Precision"],
    ascending=False
).iloc[0]["Threshold"]

print("\nBest Threshold for Maximum Recall:")
print(best_threshold)

y_valid_best_threshold = (y_valid_proba >= best_threshold).astype(int)

print("\nValidation Results After Threshold Tuning:")
print("Accuracy :", accuracy_score(y_valid, y_valid_best_threshold))
print("Precision:", precision_score(y_valid, y_valid_best_threshold, zero_division=0))
print("Recall   :", recall_score(y_valid, y_valid_best_threshold))
print("ROC-AUC  :", roc_auc_score(y_valid, y_valid_proba))

print("\nClassification Report After Threshold Tuning:")
print(classification_report(y_valid, y_valid_best_threshold))

# ============================================================
# 13. Training and Validation Learning Curve
# ============================================================

train_sizes, train_scores, valid_scores = learning_curve(
    best_model,
    X_train,
    y_train,
    cv=5,
    scoring="recall",
    train_sizes=np.linspace(0.1, 1.0, 5),
    n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
train_std = train_scores.std(axis=1)

valid_mean = valid_scores.mean(axis=1)
valid_std = valid_scores.std(axis=1)

plt.figure(figsize=(9, 6))
plt.plot(train_sizes, train_mean, marker="o", label="Training Recall")
plt.plot(train_sizes, valid_mean, marker="o", label="Validation Recall")

plt.fill_between(
    train_sizes,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.2
)

plt.fill_between(
    train_sizes,
    valid_mean - valid_std,
    valid_mean + valid_std,
    alpha=0.2
)

plt.xlabel("Training Set Size")
plt.ylabel("Recall")
plt.title("Training vs Validation Recall Learning Curve")
plt.legend()
plt.show()

# ============================================================
# 14. Feature Importance
# ============================================================

# Get feature names after preprocessing
preprocessor_fitted = best_model.named_steps["preprocessor"]

num_features = list(numeric_features)

cat_features = []
if len(categorical_features) > 0:
    cat_encoder = preprocessor_fitted.named_transformers_["cat"]["encoder"]
    cat_features = list(cat_encoder.get_feature_names_out(categorical_features))

all_features = num_features + cat_features

importances = best_model.named_steps["model"].feature_importances_

feature_importance_df = pd.DataFrame({
    "Feature": all_features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop 20 Important Features:")
print(feature_importance_df.head(20))

plt.figure(figsize=(10, 8))
sns.barplot(
    data=feature_importance_df.head(20),
    x="Importance",
    y="Feature"
)
plt.title("Top 20 Feature Importances - Random Forest")
plt.show()
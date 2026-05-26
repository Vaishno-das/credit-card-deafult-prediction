import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, learning_curve
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report
)


sns.set(style="whitegrid")

# ============================================================
# 1. Load Data
# ============================================================

import pandas as pd

file_path = "CreditCard.csv"
df = pd.read_csv(file_path)


df.columns = df.columns.str.strip()
print(df.columns.tolist())

# ============================================================
# 2. Target Column
# ============================================================

target_col = "Class"
# If dataset contains ID column
if "ID" in df.columns:
    df = df.drop(columns=["ID"])

# Features and Target
X = df.drop(columns=[target_col])
y = df[target_col]

print("\nTarget distribution:")
print(y.value_counts())
X_encoded = pd.get_dummies(X, drop_first=True)


# ============================================================
# 3. Train Validation Split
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

numeric_features = X_encoded.columns
categorical_features = []

numeric_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = "drop"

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
    n_estimators=300,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    class_weight="balanced",
    random_state=42,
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
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [5, 10, 15, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", "log2"],
    "model__bootstrap": [True, False]
}

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=20,
    scoring="recall",
    cv=5,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

# ============================================================
# Handle Categorical Columns Before SMOTE
# ============================================================

# Convert categorical columns into numeric using one-hot encoding
X_encoded = pd.get_dummies(X, drop_first=True)




# Apply SMOTE safely
smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train,
    y_train
)

# Train model
search.fit(X_train_resampled, y_train_resampled)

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
# 8. Metrics
# ============================================================

def print_metrics(y_true, y_pred, y_proba, dataset_name):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_proba)
    f1 = f1_score(y_true, y_pred)

    print(f"\n{dataset_name} Results")
    print("-" * 40)
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"F1 Score  : {f1:.4f}")

print_metrics(y_train, y_train_pred, y_train_proba, "Training")
print_metrics(y_valid, y_valid_pred, y_valid_proba, "Validation")

print("\nValidation Classification Report:")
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
# 12. Threshold Tuning for Better Recall
# ============================================================

thresholds_to_test = np.arange(0.3, 0.7, 0.02)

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

print("\nThreshold Results:")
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

# Select threshold with highest recall
best_threshold = threshold_df.sort_values(
    by=["Recall", "Precision"],
    ascending=False
).iloc[0]["Threshold"]

print("\nBest Threshold for High Recall:")
print(best_threshold)

y_valid_best_threshold = (y_valid_proba >= best_threshold).astype(int)

print("\nValidation Results After Threshold Tuning:")
print("Accuracy :", accuracy_score(y_valid, y_valid_best_threshold))
print("Precision:", precision_score(y_valid, y_valid_best_threshold, zero_division=0))
print("Recall   :", recall_score(y_valid, y_valid_best_threshold))
print("ROC-AUC  :", roc_auc_score(y_valid, y_valid_proba))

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
valid_mean = valid_scores.mean(axis=1)

plt.figure(figsize=(9, 6))
plt.plot(train_sizes, train_mean, marker="o", label="Training Recall")
plt.plot(train_sizes, valid_mean, marker="o", label="Validation Recall")
plt.xlabel("Training Set Size")
plt.ylabel("Recall")
plt.title("Training vs Validation Recall")
plt.legend()
plt.show()

# ============================================================
# 14. Feature Importance
# ============================================================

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
plt.title("Top 20 Feature Importances")
plt.show()
import joblib

joblib.dump(best_model, "credit_card_model.pkl")

print("Model saved successfully")
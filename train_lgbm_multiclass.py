# train_lgbm_multiclass.py
# ------------------------
# Usage:
#   python train_lgbm_multiclass.py --csv dataset.csv
# (expects a 'label' column with class names)

import argparse
import json
import os
from collections import Counter

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import matplotlib.pyplot as plt

# ------------------------
# 1) Parse arguments
# ------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--csv", type=str, required=True, help="Path to combined dataset CSV with a 'label' column")
parser.add_argument("--test_size", type=float, default=0.2, help="Test split size")
parser.add_argument("--random_state", type=int, default=42)
args = parser.parse_args()

# ------------------------
# 2) Load data
# ------------------------
df = pd.read_csv(args.csv)

if "label" not in df.columns:
    raise ValueError("CSV must contain a 'label' column with class names.")

# Basic clean-up: drop fully-empty columns
df = df.dropna(axis=1, how="all")

# Separate features/labels
y_raw = df["label"].astype(str)
X = df.drop(columns=["label"])

# ------------------------
# 3) Make all features numeric
#    (LightGBM can handle NaN; convert string/object cols to category codes)
# ------------------------
for col in X.columns:
    if X[col].dtype == "object":
        X[col] = X[col].astype("category").cat.codes

# Optional: replace inf with NaN
X = X.replace([np.inf, -np.inf], np.nan)

# ------------------------
# 4) Encode labels
# ------------------------
le = LabelEncoder()
y = le.fit_transform(y_raw)

class_names = list(le.classes_)
print("Classes:", class_names)

# ------------------------
# 5) Show class balance & compute sample weights (helps with imbalance)
# ------------------------
counts = Counter(y)
print("Class counts:", {class_names[k]: v for k, v in counts.items()})

# Inverse frequency weights (normalized)
total = sum(counts.values())
weights = {cls: total / (len(counts) * cnt) for cls, cnt in counts.items()}
sample_weight = np.array([weights[c] for c in y])

# ------------------------
# 6) Train/test split
# ------------------------
X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
    X, y, sample_weight, test_size=args.test_size, random_state=args.random_state, stratify=y
)

# ------------------------
# 7) LightGBM datasets
# ------------------------
train_data = lgb.Dataset(X_train, label=y_train, weight=w_train, free_raw_data=False)
valid_data = lgb.Dataset(X_test, label=y_test, weight=w_test, free_raw_data=False)

# ------------------------
# 8) Params & training
# ------------------------
params = {
    "objective": "multiclass",
    "num_class": len(class_names),
    "metric": "multi_logloss",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": args.random_state,
}

model = lgb.train(
    params,
    train_data,
    valid_sets=[valid_data],
    num_boost_round=1000,
    callbacks=[
        lgb.early_stopping(50),
        lgb.log_evaluation(50)
    ]
)

# ------------------------
# 9) Evaluate
# ------------------------
y_proba = model.predict(X_test, num_iteration=model.best_iteration)
y_pred = y_proba.argmax(axis=1)

acc = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")

print("\nAccuracy:", round(acc, 4))
print("Macro F1:", round(f1_macro, 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=class_names))
cm = confusion_matrix(y_test, y_pred)

# Save confusion matrix plot (nice for hackathon judges)
plt.figure()
plt.imshow(cm, interpolation="nearest")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
tick_marks = np.arange(len(class_names))
plt.xticks(tick_marks, class_names, rotation=45, ha="right")
plt.yticks(tick_marks, class_names)
plt.tight_layout()
plt.savefig("confusion_matrix.png", bbox_inches="tight")
print("Saved: confusion_matrix.png")

# ------------------------
# 10) Save model & label map
# ------------------------
os.makedirs("artifacts", exist_ok=True)
model_path = os.path.join("artifacts", "lgbm_attack_model.txt")
labels_path = os.path.join("artifacts", "label_mapping.json")
features_path = os.path.join("artifacts", "feature_names.json")

model.save_model(model_path, num_iteration=model.best_iteration)
with open(labels_path, "w") as f:
    json.dump({"classes": class_names}, f, indent=2)
with open(features_path, "w") as f:
    json.dump({"features": X.columns.tolist()}, f, indent=2)
print(f"Saved model → {model_path}")
print(f"Saved labels → {labels_path}")
print(f"Saved features → {features_path}")

# ------------------------
# 11) Tiny real-time simulation (reads test rows one by one)
# ------------------------
print("\n--- Real-time simulation (first 10 rows) ---")
for i in range(min(10, len(X_test))):
    proba = model.predict(X_test.iloc[i:i+1], num_iteration=model.best_iteration)[0]
    pred_idx = int(np.argmax(proba))
    print({
        "predicted": class_names[pred_idx],
        "confidence": round(float(max(proba)), 3),
        "true": class_names[y_test[i]]
    })

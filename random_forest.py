import pandas as pd
import numpy as np
import os
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score
)
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns


# STEP 1: LOAD DATASET
def load_dataset(path: str) -> pd.DataFrame:
    print(f"\n[+] Loading dataset: {path}")  # cicids2017 dataset to trained my  model 
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")
    
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()  # Remove whitespace from column names
    print(f"    Shape: {df.shape}")
    print(f"    Columns: {list(df.columns[:5])} ...")
    return df

# STEP 2: PREPROCESS

def preprocess(df: pd.DataFrame, label_col: str):
    print("\n[+] Preprocessing...")

    # Drop duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"    Removed {before - len(df)} duplicate rows")

    # Replace inf values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Drop columns with >50% missing values
    thresh = len(df) * 0.5
    df = df.dropna(thresh=thresh, axis=1)

    # Fill remaining NaN with column median
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Normalize label names (strip, lowercase)
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()

    # Unify "benign" labels across datasets
    benign_aliases = ["benign", "normal", "legitimate", "0"]
    df[label_col] = df[label_col].apply(
        lambda x: "benign" if x in benign_aliases else x
    )

    print(f"    Label distribution:\n{df[label_col].value_counts().to_string()}")
    return df

#STEP 3: BALANCE DATASET (Oversample minority)

def balance_dataset(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    print("\n[+] Balancing dataset...")
    majority_class = df[label_col].value_counts().idxmax()
    majority_count = df[label_col].value_counts().max()

    balanced_frames = []
    for label, group in df.groupby(label_col):
        if label == majority_class:
            balanced_frames.append(group)
        else:
            # Oversample minority classes
            oversampled = resample(
                group,
                replace=True,
                n_samples=min(majority_count, max(len(group) * 3, 500)),
                random_state=CONFIG["random_state"]
            )
            balanced_frames.append(oversampled)

    balanced_df = pd.concat(balanced_frames).sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"    Balanced shape: {balanced_df.shape}")
    return balanced_df

# STEP 4: FEATURE ENGINEERING

def prepare_features(df: pd.DataFrame, label_col: str):
    print("\n[+] Preparing features...")

    # Drop non-numeric / ID columns
    drop_cols = ["Flow ID", "Source IP", "Destination IP", "Timestamp",
                 "src_ip", "dst_ip", "timestamp", "flow_id"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Encode label
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    X = df.drop(columns=[label_col])

    # Keep only numeric columns
    X = X.select_dtypes(include=[np.number])

    print(f"    Features: {X.shape[1]}")
    print(f"    Classes : {list(le.classes_)}")

    return X, y, le



# STEP 5: TRAIN RANDOM FOREST

def train_random_forest(X_train, y_train):
    print("\n[+] Training Random Forest...")
    print(f"    Trees     : {CONFIG['n_estimators']}")
    print(f"    Max Depth : {CONFIG['max_depth']}")
    print(f"    CPU Cores : {CONFIG['n_jobs']}")

    rf = RandomForestClassifier(
        n_estimators=CONFIG["n_estimators"],
        max_depth=CONFIG["max_depth"],
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",           # Handles imbalance automatically
        random_state=CONFIG["random_state"],
        n_jobs=CONFIG["n_jobs"],
        verbose=1
    )
    rf.fit(X_train, y_train)
    print("    Training complete.")
    return rf

# STEP 6: EVALUATE

def evaluate(model, X_test, y_test, le: LabelEncoder):
    print("\n[+] Evaluating model...")
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="weighted")
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n    Accuracy  : {acc:.4f}")
    print(f"    F1 Score  : {f1:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")

    print("\n    Per-Class Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    # False Positive Rate (FPR) for benign class
    try:
        benign_idx = list(le.classes_).index("benign")
        cm = confusion_matrix(y_test, y_pred)
        FP = cm[:, benign_idx].sum() - cm[benign_idx, benign_idx]
        TN = cm[benign_idx, benign_idx]
        FPR = FP / (FP + TN) if (FP + TN) > 0 else 0
        print(f"    False Positive Rate (benign): {FPR:.4f}")
    except ValueError:
        pass

    return y_pred

# STEP 7: CROSS VALIDATION

def cross_validate(model, X, y):
    print("\n[+] Running 5-Fold Stratified Cross Validation...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=CONFIG["random_state"])
    scores = cross_val_score(model, X, y, cv=skf, scoring="f1_weighted", n_jobs=CONFIG["n_jobs"])
    print(f"    CV F1 Scores : {np.round(scores, 4)}")
    print(f"    Mean F1      : {scores.mean():.4f} ± {scores.std():.4f}")

# STEP 8: PLOTS

def plot_feature_importance(model, feature_names, top_n=20):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=(12, 6))
    plt.title(f"Top {top_n} Feature Importances - Random Forest")
    plt.bar(range(top_n), importances[indices], align="center", color="steelblue")
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()
    print("    Saved: feature_importance.png")


def plot_confusion_matrix(y_test, y_pred, le: LabelEncoder):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Random Forest IDS")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("    Saved: confusion_matrix.png")



# STEP 9: SAVE MODEL & ARTIFACTS
def save_artifacts(model, scaler, le):
    joblib.dump(model,  CONFIG["model_save_path"])
    joblib.dump(scaler, CONFIG["scaler_save_path"])
    joblib.dump(le,     CONFIG["encoder_save_path"])
    print(f"\n[+] Saved model   → {CONFIG['model_save_path']}")
    print(f"    Saved scaler  → {CONFIG['scaler_save_path']}")
    print(f"    Saved encoder → {CONFIG['encoder_save_path']}")



# STEP 10: PREDICT ON NEW DATA (Inference)

def predict_new(flow_features: dict):
    """
    Use this function in Stage 3 of your pipeline.
    Pass a dict of flow features extracted by CICFlowMeter.
    Returns: predicted label string
    """
    model  = joblib.load(CONFIG["model_save_path"])
    scaler = joblib.load(CONFIG["scaler_save_path"])
    le     = joblib.load(CONFIG["encoder_save_path"])

    df = pd.DataFrame([flow_features])
    df = df.select_dtypes(include=[np.number])
    df_scaled = scaler.transform(df)

    pred_idx   = model.predict(df_scaled)[0]
    pred_proba = model.predict_proba(df_scaled)[0].max()
    pred_label = le.inverse_transform([pred_idx])[0]

    return {
        "label": pred_label,
        "confidence": round(pred_proba * 100, 2),
        "is_threat": pred_label != "benign"
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Hybrid IDS — Random Forest Training Pipeline")
    print("=" * 55)

    # 1. Load
    df = load_dataset(CONFIG["dataset_path"])

    # 2. Preprocess
    df = preprocess(df, CONFIG["label_column"])

    # 3. Balance
    df = balance_dataset(df, CONFIG["label_column"])

    # 4. Features
    X, y, le = prepare_features(df, CONFIG["label_column"])
    feature_names = list(X.columns)

    # 5. Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 6. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y,
        test_size=CONFIG["test_size"],
        stratify=y,
        random_state=CONFIG["random_state"]
    )
    print(f"\n[+] Train size: {len(X_train)} | Test size: {len(X_test)}")

    # 7. Train
    model = train_random_forest(X_train, y_train)

    # 8. Evaluate
    y_pred = evaluate(model, X_test, y_test, le)

    # 9. Cross-validate
    cross_validate(model, X_scaled, y)

    # 10. Plots
    print("\n[+] Generating plots...")
    plot_feature_importance(model, feature_names, CONFIG["top_n_features"])
    plot_confusion_matrix(y_test, y_pred, le)

    # 11. Save
    save_artifacts(model, scaler, le)

    print("\n[✓] Pipeline complete. Ready for Stage 3 integration.")
    print("=" * 55)


if __name__ == "__main__":
    main()

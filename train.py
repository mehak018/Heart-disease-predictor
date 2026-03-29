"""
train.py — Heart Disease Risk Predictor
Trains SVM and Random Forest on the UCI Cleveland dataset,
evaluates both, and saves the best model + scaler.
"""

import os
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")          # headless backend
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, confusion_matrix, roc_curve
)

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE   = Path(__file__).parent
DATA   = BASE / "data"
MODELS = BASE / "models"
PLOTS  = BASE / "plots"
for d in [DATA, MODELS, PLOTS]:
    d.mkdir(exist_ok=True)

print("=" * 60)
print("  Heart Disease Risk Predictor — Training Pipeline")
print("=" * 60)

# ── 1. Load / Download Dataset ────────────────────────────────────────────────
print("\n[1/6] Loading dataset …")

CSV_PATH = DATA / "heart.csv"

if not CSV_PATH.exists():
    # Download UCI Cleveland data via ucimlrepo (pip install ucimlrepo)
    try:
        from ucimlrepo import fetch_ucirepo
        heart = fetch_ucirepo(id=45)          # UCI Heart Disease
        X_raw = heart.data.features
        y_raw = heart.data.targets

        # Target: 0 = no disease, 1+ = disease → binary
        df = X_raw.copy()
        df.columns = ["age","sex","cp","trestbps","chol","fbs",
                      "restecg","thalach","exang","oldpeak","slope","ca","thal"]
        df["target"] = (y_raw.values.ravel() > 0).astype(int)
        df.to_csv(CSV_PATH, index=False)
        print(f"   Downloaded & saved → {CSV_PATH}")
    except Exception as e:
        # Fallback: use a small embedded sample so the script still runs
        print(f"   ucimlrepo unavailable ({e}). Using bundled sample data.")
        _sample = """age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal,target
63,1,3,145,233,1,0,150,0,2.3,0,0,1,1
37,1,2,130,250,0,1,187,0,3.5,0,0,2,1
41,0,1,130,204,0,0,172,0,1.4,2,0,2,0
56,1,1,120,236,0,1,178,0,0.8,2,0,2,0
57,0,0,120,354,0,1,163,1,0.6,2,0,2,0
57,1,0,140,192,0,1,148,0,0.4,1,0,1,0
56,0,1,140,294,0,0,153,0,1.3,1,0,2,0
44,1,1,120,263,0,1,173,0,0,2,0,3,0
52,1,2,172,199,1,1,162,0,0.5,2,0,3,0
57,1,2,150,168,0,1,174,0,1.6,2,0,2,0
54,1,0,140,239,0,1,160,0,1.2,2,0,2,0
48,0,2,130,275,0,1,139,0,0.2,2,0,2,0
49,1,1,130,266,0,1,171,0,0.6,2,0,2,0
64,1,3,110,211,0,0,144,1,1.8,1,0,2,0
58,0,3,150,283,1,0,162,0,1,2,0,2,0
50,1,2,129,196,0,1,163,0,0,2,0,2,0
58,1,0,112,230,0,0,165,0,2.5,1,1,3,1
58,1,2,120,284,0,0,160,0,1.8,1,0,3,1
52,1,3,128,255,0,1,161,1,0,2,1,3,1
66,1,3,120,302,0,0,151,0,0.4,1,0,2,0
54,0,2,108,267,0,0,167,0,0,2,0,2,0
69,1,3,160,234,1,0,131,0,0.1,1,1,2,0
67,1,0,120,237,0,1,71,0,1,1,0,2,1
45,0,1,138,236,0,0,152,1,0.2,1,0,2,0
64,1,0,128,263,0,1,105,1,0.2,1,1,3,1
57,1,0,110,335,0,1,143,1,3,1,1,3,1
47,1,0,112,204,0,1,143,0,0.1,2,0,2,0
45,1,3,128,308,0,0,170,0,0,2,0,2,0
70,1,0,145,174,0,1,125,1,2.6,0,0,3,1
67,0,0,106,223,0,1,142,0,0.3,2,2,2,0"""
        with open(CSV_PATH, "w") as f:
            f.write(_sample)

df = pd.read_csv(CSV_PATH)

# Handle missing values (UCI uses '?' which pandas reads as NaN after dtype coercion)
df.replace("?", np.nan, inplace=True)
df = df.apply(pd.to_numeric, errors="coerce")

# Ensure binary target
if "target" in df.columns and df["target"].max() > 1:
    df["target"] = (df["target"] > 0).astype(int)

df.dropna(inplace=True)
print(f"   Rows: {len(df)}  |  Positive cases: {df['target'].sum()}  |  Features: {df.shape[1]-1}")

# ── 2. EDA plots ──────────────────────────────────────────────────────────────
print("\n[2/6] Generating EDA plots …")

FEATURE_NAMES = ["age","sex","cp","trestbps","chol","fbs",
                 "restecg","thalach","exang","oldpeak","slope","ca","thal"]

fig, axes = plt.subplots(3, 5, figsize=(20, 12))
fig.patch.set_facecolor("#0f0c29")
axes = axes.flatten()
for i, feat in enumerate(FEATURE_NAMES):
    ax = axes[i]
    ax.set_facecolor("#1a1a3e")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    df[df["target"]==0][feat].hist(ax=ax, bins=15, alpha=0.7, color="#818cf8", label="No Disease")
    df[df["target"]==1][feat].hist(ax=ax, bins=15, alpha=0.7, color="#f9a8d4", label="Disease")
    ax.set_title(feat, color="white", fontsize=11)
    ax.tick_params(colors="white")
for j in range(i+1, len(axes)):
    axes[j].set_visible(False)
axes[0].legend(fontsize=9)
fig.suptitle("Feature Distributions by Heart Disease Status", color="white", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(PLOTS / "eda_distributions.png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()

# Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 10))
fig.patch.set_facecolor("#0f0c29")
ax.set_facecolor("#1a1a3e")
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, ax=ax, cmap="coolwarm", annot=True, fmt=".2f",
            annot_kws={"size": 8}, linewidths=0.5, linecolor="#333")
ax.set_title("Feature Correlation Matrix", color="white", fontsize=14, pad=15)
plt.xticks(color="white"); plt.yticks(color="white")
plt.tight_layout()
plt.savefig(PLOTS / "correlation_heatmap.png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print("   Saved → plots/eda_distributions.png, plots/correlation_heatmap.png")

# ── 3. Prepare data ───────────────────────────────────────────────────────────
print("\n[3/6] Preparing data …")

X = df[FEATURE_NAMES].values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"   Train: {len(X_train)}  |  Test: {len(X_test)}")

# ── 4. Train & Tune Models ────────────────────────────────────────────────────
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

## SVM
print("\n[4/6] Training SVM (with GridSearchCV) …")
svm_params = {
    "C":      [0.1, 1, 10, 50],
    "kernel": ["rbf", "linear"],
    "gamma":  ["scale", "auto"],
}
svm_grid = GridSearchCV(
    SVC(probability=True, random_state=42),
    svm_params, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=0
)
svm_grid.fit(X_train_sc, y_train)
svm_best = svm_grid.best_estimator_
print(f"   Best SVM params: {svm_grid.best_params_}")

## Random Forest
print("   Training Random Forest (with GridSearchCV) …")
rf_params = {
    "n_estimators":     [100, 200, 300],
    "max_depth":        [None, 5, 10],
    "min_samples_split":[2, 5],
}
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_params, cv=cv, scoring="roc_auc", n_jobs=-1, verbose=0
)
rf_grid.fit(X_train_sc, y_train)
rf_best = rf_grid.best_estimator_
print(f"   Best RF params:  {rf_grid.best_params_}")

# ── 5. Evaluate ───────────────────────────────────────────────────────────────
print("\n[5/6] Evaluating models …")

def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]
    acc     = accuracy_score(y_te, y_pred)
    auc     = roc_auc_score(y_te, y_proba)
    print(f"\n   ── {name} ──")
    print(f"   Accuracy : {acc*100:.2f}%")
    print(f"   AUC-ROC  : {auc:.4f}")
    print(classification_report(y_te, y_pred, target_names=["No Disease","Disease"]))
    return acc, auc, y_pred, y_proba

svm_acc, svm_auc, svm_pred, svm_proba = evaluate("SVM",           svm_best, X_train_sc, y_train, X_test_sc, y_test)
rf_acc,  rf_auc,  rf_pred,  rf_proba  = evaluate("Random Forest", rf_best,  X_train_sc, y_train, X_test_sc, y_test)

# ── Comparison plots ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor("#0f0c29")

# Confusion matrices
for ax, preds, title in zip(axes[:2],
                             [svm_pred, rf_pred],
                             ["SVM", "Random Forest"]):
    ax.set_facecolor("#1a1a3e")
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                cmap="magma", cbar=False,
                xticklabels=["No Disease","Disease"],
                yticklabels=["No Disease","Disease"])
    ax.set_title(f"{title} — Confusion Matrix", color="white")
    ax.set_xlabel("Predicted", color="white")
    ax.set_ylabel("Actual", color="white")
    ax.tick_params(colors="white")

# ROC curves
ax = axes[2]
ax.set_facecolor("#1a1a3e")
for preds, name, color in [
    (svm_proba,  f"SVM (AUC={svm_auc:.3f})",  "#818cf8"),
    (rf_proba,   f"RF  (AUC={rf_auc:.3f})",   "#f9a8d4"),
]:
    fpr, tpr, _ = roc_curve(y_test, preds)
    ax.plot(fpr, tpr, color=color, lw=2, label=name)
ax.plot([0,1],[0,1],"--", color="#555")
ax.set_xlabel("FPR", color="white"); ax.set_ylabel("TPR", color="white")
ax.set_title("ROC Curves", color="white")
ax.legend(facecolor="#1a1a3e", labelcolor="white")
ax.tick_params(colors="white")
for sp in ax.spines.values(): sp.set_edgecolor("#444")

plt.tight_layout()
plt.savefig(PLOTS / "model_comparison.png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()

# Feature importance (RF)
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor("#0f0c29"); ax.set_facecolor("#1a1a3e")
imp = pd.Series(rf_best.feature_importances_, index=FEATURE_NAMES).sort_values()
colors = ["#818cf8" if v < imp.median() else "#f9a8d4" for v in imp]
imp.plot(kind="barh", ax=ax, color=colors)
ax.set_title("Random Forest — Feature Importances", color="white", fontsize=13)
ax.tick_params(colors="white")
for sp in ax.spines.values(): sp.set_edgecolor("#444")
plt.tight_layout()
plt.savefig(PLOTS / "feature_importance.png", dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()

print("\n   Saved → plots/model_comparison.png, plots/feature_importance.png")

# ── 6. Save best model ────────────────────────────────────────────────────────
print("\n[6/6] Saving best model …")

if svm_auc >= rf_auc:
    best_model, best_name, best_acc, best_auc = svm_best, "SVM", svm_acc, svm_auc
else:
    best_model, best_name, best_acc, best_auc = rf_best, "Random Forest", rf_acc, rf_auc

joblib.dump(best_model, MODELS / "best_model.pkl")
joblib.dump(scaler,     MODELS / "scaler.pkl")
joblib.dump({"model_name": best_name, "accuracy": best_acc, "roc_auc": best_auc},
            MODELS / "meta.pkl")

print(f"   ✅ Best model: {best_name}  |  Accuracy: {best_acc*100:.2f}%  |  AUC: {best_auc:.4f}")
print(f"   Saved → models/best_model.pkl, models/scaler.pkl, models/meta.pkl")
print("\n" + "="*60)
print("  Training complete! Run:  streamlit run app.py")
print("="*60 + "\n")
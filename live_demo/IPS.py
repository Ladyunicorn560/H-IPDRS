import numpy as np
import pandas as pd
import time
import warnings
import joblib
import shap

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_curve,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    f1_score
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. LOAD DATA
# ============================================================

train_df = pd.read_csv("Dashboard_imp/balanced_ids_preprocessed_train.csv")
test_df  = pd.read_csv("Dashboard_imp/balanced_ids_preprocessed_test.csv")

FEATURES = [c for c in train_df.columns
            if c not in ['attacktype','dataset_source','is_attack']]

X = train_df[FEATURES]
y = train_df['is_attack']

X_test = test_df[FEATURES]
y_test = test_df['is_attack']

print("Train size:", len(X))
print("Test size :", len(X_test))

# ============================================================
# 2. TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# ============================================================
# 3. CALIBRATED RANDOM FOREST
# ============================================================

rf = RandomForestClassifier(
    n_estimators=400,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)

model = CalibratedClassifierCV(
    rf,
    method='sigmoid',
    cv=5
)

model.fit(X_train, y_train)

# ============================================================
# 4. ADAPTIVE THRESHOLDING
# ============================================================

val_probs = model.predict_proba(X_val)[:,1]
fpr, tpr, thresholds = roc_curve(y_val, val_probs)

# Youden
youden = tpr - fpr
youden_idx = np.argmax(youden)
youden_threshold = thresholds[youden_idx]

# FPR constrained ≤1%
fpr_limit = 0.01
valid = np.where(fpr <= fpr_limit)[0]

if len(valid) > 0:
    constrained_threshold = thresholds[valid[-1]]
else:
    constrained_threshold = youden_threshold

FINAL_THRESHOLD = max(youden_threshold, constrained_threshold)

print("\nYouden Threshold:", round(youden_threshold,6))
print("FPR-Constrained Threshold:", round(constrained_threshold,6))
print("Final Adaptive Threshold:", round(FINAL_THRESHOLD,6))

# ============================================================
# 5. IPS DECISION ENGINE
# ============================================================

start = time.time()

test_probs = model.predict_proba(X_test)[:,1]

final_preds = []
grey_indices = []

for i, prob in enumerate(test_probs):

    if prob < 0.5:
        final_preds.append(0)

    elif 0.5 <= prob < FINAL_THRESHOLD:
        final_preds.append(0)
        grey_indices.append(i)

    else:
        final_preds.append(1)

end = time.time()

final_preds = np.array(final_preds)

# ============================================================
# 6. FULL METRICS
# ============================================================

tn, fp, fn, tp = confusion_matrix(y_test, final_preds).ravel()

accuracy  = accuracy_score(y_test, final_preds)
precision = tp/(tp+fp)
recall    = tp/(tp+fn)
specificity = tn/(tn+fp)
fpr_final = fp/(fp+tn)
f1        = f1_score(y_test, final_preds)
mcc       = matthews_corrcoef(y_test, final_preds)
roc_auc   = roc_auc_score(y_test, test_probs)
pr_auc    = average_precision_score(y_test, test_probs)

latency = (end - start)/len(X_test)*1000
throughput = 1000/latency

print("\n====== ADAPTIVE IPS RESULTS ======")
print("Accuracy     :", round(accuracy,4))
print("Precision    :", round(precision,4))
print("Recall (TPR) :", round(recall,4))
print("Specificity  :", round(specificity,4))
print("FPR          :", round(fpr_final,4))
print("F1-score     :", round(f1,4))
print("MCC          :", round(mcc,4))
print("ROC-AUC      :", round(roc_auc,4))
print("PR-AUC       :", round(pr_auc,4))
print("Latency (ms/sample):", round(latency,4))
print("Throughput (flows/sec):", int(throughput))

# ============================================================
# 7. STATIC BASELINE COMPARISON
# ============================================================

static_preds = (test_probs >= 0.5).astype(int)
tn_s, fp_s, fn_s, tp_s = confusion_matrix(y_test, static_preds).ravel()

print("\n=== STATIC THRESHOLD (0.5) ===")
print("FPR:", round(fp_s/(fp_s+tn_s),4))
print("MCC:", round(matthews_corrcoef(y_test, static_preds),4))

# ============================================================
# 8. OVERFITTING CHECK
# ============================================================

train_probs = model.predict_proba(X_train)[:,1]

print("\n=== GENERALIZATION CHECK ===")
print("Train ROC-AUC:", round(roc_auc_score(y_train, train_probs),6))
print("Test  ROC-AUC:", round(roc_auc,6))

# ============================================================
# 9. CONDITIONAL SHAP (GREY ZONE ONLY)
# ============================================================

print("\nGrey Zone Samples:", len(grey_indices))
explain_rate = len(grey_indices)/len(X_test)
print("Explain Rate:", round(explain_rate,4))

print("\nRunning Conditional SHAP (Grey Zone Only)...")

if len(grey_indices) > 0:

    rf_model = model.calibrated_classifiers_[0].estimator
    explainer = shap.TreeExplainer(rf_model)

    explain_samples = X_test.iloc[grey_indices[:200]]

    shap_values = explainer.shap_values(
        explain_samples,
        check_additivity=False
    )

    # ===== Robust handling for different SHAP formats =====
    if isinstance(shap_values, list):
        shap_values_to_plot = shap_values[1]   # attack class

    elif len(shap_values.shape) == 3:
        shap_values_to_plot = shap_values[:, :, 1]

    else:
        shap_values_to_plot = shap_values

    shap.summary_plot(
        shap_values_to_plot,
        explain_samples,
        show=False
    )

print("Conditional SHAP complete.")


# ============================================================
# 10. SAVE MODEL
# ============================================================

joblib.dump({
    "model": model,
    "threshold": FINAL_THRESHOLD,
    "features": FEATURES
}, "final_adaptive_ips.pkl")

print("\nDeployable Adaptive IPS model saved.")

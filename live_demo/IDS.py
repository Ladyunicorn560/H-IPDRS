import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from tqdm import tqdm
from collections import Counter

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# ============================================================
# CONFIG
# ============================================================
TOP_K = 3   # number of groups to try (soft routing)

# ============================================================
# LOAD DATA
# ============================================================
train_df = pd.read_csv("Dashboard_imp/balanced_ids_preprocessed_train.csv")
test_df  = pd.read_csv("Dashboard_imp/balanced_ids_preprocessed_test.csv")

print("Train size:", len(train_df))
print("Test size :", len(test_df))

# ============================================================
# ATTACK → GROUP MAPPING
# ============================================================
ATTACK_GROUP_MAPPING = {
    'Normal':'Normal',

    # DoS
    'Neptune_DoS':'DoS','Smurf_DoS':'DoS','Back_DoS':'DoS','Teardrop_DoS':'DoS',
    'Land_DoS':'DoS','Pod_DoS':'DoS','Apache2_DoS':'DoS','ProcessTable_DoS':'DoS',
    'MailBomb_DoS':'DoS','UDPStorm_DoS':'DoS','Worm_DoS':'DoS',
    'DoS_Hulk':'DoS','DoS_GoldenEye':'DoS','DoS_Slowloris':'DoS',
    'DoS_SlowHTTPTest':'DoS','DDoS_Attack':'DoS',
    'DoS_Attack':'DoS','Fuzzers_Attack':'DoS',

    # Probe
    'Satan_Probe':'Probe','IPSweep_Probe':'Probe','PortSweep_Probe':'Probe',
    'Nmap_Probe':'Probe','PortScan_Probe':'Probe','Saint_Probe':'Probe',
    'MScan_Probe':'Probe','Reconnaissance_Probe':'Probe','Analysis_Probe':'Probe',

    # R2L
    'WarezMaster_R2L':'R2L','WarezClient_R2L':'R2L',
    'GuessPasswd_R2L':'R2L','NSL-KDD_guess_passwd':'R2L',
    'FTPWrite_R2L':'R2L','NSL-KDD_ftp_write':'R2L',
    'Multihop_R2L':'R2L','IMAP_R2L':'R2L',
    'PHF_R2L':'R2L','Xlock_R2L':'R2L','Xsnoop_R2L':'R2L','Spy_R2L':'R2L',
    'Named_R2L':'R2L','Sendmail_R2L':'R2L',
    'SNMPGetAttack_R2L':'R2L','SNMPGuess_R2L':'R2L','HTTPTunnel_R2L':'R2L',

    # Web
    'WebAttack_BruteForce':'Web','WebAttack_XSS':'Web',
    'WebAttack_SQLInjection':'Web',
    'CICIDS2017_web_attack_brute_force':'Web',
    'CICIDS2017_web_attack_xss':'Web',
    'CICIDS2017_web_attack_sql_injection':'Web',
    'CICIDS2017_ssh_patator':'Web',
    'CICIDS2017_ftp_patator':'Web',

    # Bot
    'Bot_Attack':'Bot','Exploits_Attack':'Bot','Backdoor_Attack':'Bot',
    'Shellcode_Attack':'Bot','Worms_Attack':'Bot','Generic_Attack':'Bot',
    'Infiltration_Attack':'Bot','Heartbleed_Attack':'Bot',

    # U2R (DROP)
    'Rootkit_U2R':'U2R','LoadModule_U2R':'U2R',
    'BufferOverflow_U2R':'U2R','NSL-KDD_buffer_overflow':'U2R',
    'PS_U2R':'U2R','Perl_U2R':'U2R',
    'SQLAttack_U2R':'U2R','Xterm_U2R':'U2R'
}

train_df['attack_group'] = train_df['attacktype'].map(ATTACK_GROUP_MAPPING)
test_df['attack_group']  = test_df['attacktype'].map(ATTACK_GROUP_MAPPING)

# Drop U2R
#train_df = train_df[train_df.attack_group != 'U2R'].reset_index(drop=True)
#test_df  = test_df[test_df.attack_group  != 'U2R'].reset_index(drop=True)

print("Groups used:", train_df.attack_group.unique())

# ============================================================
# FEATURES
# ============================================================
FEATURES = [
    c for c in train_df.columns
    if c not in ['attacktype','attack_group','is_attack','dataset_source']
]

# ============================================================
# LEVEL 1 — BINARY CLASSIFICATION
# ============================================================
print("\n=== LEVEL 1: Binary Classification ===")

Xtr, ytr = train_df[FEATURES], train_df['is_attack']
Xte, yte = test_df[FEATURES], test_df['is_attack']

bin_models = [
    XGBClassifier(n_estimators=400, eval_metric='logloss', tree_method='hist'),
    LGBMClassifier(n_estimators=400)
]

for m in bin_models:
    m.fit(Xtr, ytr)

bin_preds = np.round(
    np.array([m.predict(Xte) for m in bin_models]).mean(axis=0)
).astype(int)

print("Accuracy:", accuracy_score(yte, bin_preds))
print("Balanced Accuracy:", balanced_accuracy_score(yte, bin_preds))
print("Precision:", precision_score(yte, bin_preds))
print("Recall:", recall_score(yte, bin_preds))
print("Confusion Matrix:\n", confusion_matrix(yte, bin_preds))

# ============================================================
# LEVEL 2 — GROUP CLASSIFICATION (PROBABILISTIC)
# ============================================================
print("\n=== LEVEL 2: Group Classification ===")

atk_train = train_df[train_df.is_attack == 1].reset_index(drop=True)
atk_test  = test_df[test_df.is_attack == 1].reset_index(drop=True)

le_group = LabelEncoder()
ytr_g = le_group.fit_transform(atk_train.attack_group)
yte_g = le_group.transform(atk_test.attack_group)

Xtr_g = atk_train[FEATURES]
Xte_g = atk_test[FEATURES]

group_model = RandomForestClassifier(n_estimators=400, n_jobs=-1)
group_model.fit(Xtr_g, ytr_g)

# Probabilities for ALL test samples (FIXED)
group_probs_all = group_model.predict_proba(test_df[FEATURES])
group_classes = le_group.classes_

# ---- Standalone Level-2 Evaluation (attack-only) ----
atk_mask = (test_df.is_attack.values == 1)
group_preds_top1 = np.argmax(group_probs_all[atk_mask], axis=1)

print("Accuracy:", accuracy_score(yte_g, group_preds_top1))
print("Balanced Accuracy:", balanced_accuracy_score(yte_g, group_preds_top1))
print("Precision:", precision_score(yte_g, group_preds_top1, average='macro'))
print("Recall:", recall_score(yte_g, group_preds_top1, average='macro'))
print("Confusion Matrix:\n",
      confusion_matrix(yte_g, group_preds_top1))

# ============================================================
# LEVEL 3 — PER-GROUP ATTACK MODELS
# ============================================================
print("\n=== LEVEL 3: Training Per-Group Models ===")

group_attack_models = {}
group_encoders = {}

for grp in atk_train.attack_group.unique():
    df_g = atk_train[atk_train.attack_group == grp]

    le = LabelEncoder()
    y = le.fit_transform(df_g.attacktype)

    model = XGBClassifier(
        n_estimators=400,
        eval_metric='mlogloss',
        tree_method='hist'
    )
    model.fit(df_g[FEATURES], y)

    group_attack_models[grp] = model
    group_encoders[grp] = le

# ============================================================
# END-TO-END TOP-K HIERARCHICAL EVALUATION (FIXED)
# ============================================================
print(f"\n=== END-TO-END HIERARCHICAL EVALUATION (TOP-{TOP_K}) ===")

correct = 0
total = len(test_df)

for i in tqdm(range(total), desc="Evaluating end-to-end"):
    row = test_df.iloc[i]

    # -------- Level 1 --------
    if bin_preds[i] == 0:
        if row.is_attack == 0:
            correct += 1
        continue

    if row.is_attack == 0:
        continue

    # -------- Level 2: TOP-K GROUPS --------
    prob_row = group_probs_all[i]
    topk_idx = np.argsort(prob_row)[-TOP_K:][::-1]
    topk_groups = group_classes[topk_idx]

    found = False

    for grp in topk_groups:
        if grp not in group_attack_models:
            continue

        model = group_attack_models[grp]
        enc   = group_encoders[grp]

        x = row[FEATURES].values.reshape(1, -1)
        pred_attack = enc.inverse_transform(model.predict(x))[0]

        if pred_attack == row.attacktype:
            correct += 1
            found = True
            break

end_to_end_acc = correct / total

print("\n==============================")
print("End-to-End Accuracy:", round(end_to_end_acc, 4))
print("==============================")
# ============================================================
# SAVE TRAINED HIERARCHICAL IDS MODELS
# ============================================================
import pickle

# Save Level 1 models
with open("model_level1_binary.pkl", "wb") as f:
    pickle.dump(bin_models, f)

# Save Level 2 group model
with open("model_level2_group.pkl", "wb") as f:
    pickle.dump({
        "model": group_model,
        "label_encoder": le_group
    }, f)

# Save Level 3 per-group models
with open("model_level3_attacks.pkl", "wb") as f:
    pickle.dump({
        "group_models": group_attack_models,
        "group_encoders": group_encoders
    }, f)

print("✅ All IDS models saved successfully.")
import os
import joblib
import pickle

# Save Level 1 models
with open("model_level1_xgb.pkl", "wb") as f:
    pickle.dump(bin_models[0], f)

with open("model_level1_lgbm.pkl", "wb") as f:
    pickle.dump(bin_models[1], f)

# Save Level 2 model
with open("model_level2_group.pkl", "wb") as f:
    pickle.dump(group_model, f)

# Save Level 3 models
with open("model_level3_per_group.pkl", "wb") as f:
    pickle.dump(group_attack_models, f)

# Save encoders
with open("group_encoders.pkl", "wb") as f:
    pickle.dump(group_encoders, f)

# Save label encoder for groups
with open("group_label_encoder.pkl", "wb") as f:
    pickle.dump(le_group, f)

print("\n✅ All IDS models saved successfully.")
print("\nSaving hierarchical IDS models...")

os.makedirs("models", exist_ok=True)

joblib.dump(bin_models, "models/bin_models.pkl")
joblib.dump(group_model, "models/group_model.pkl")
joblib.dump(group_attack_models, "models/group_attack_models.pkl")
joblib.dump(group_encoders, "models/group_encoders.pkl")
joblib.dump(le_group, "models/le_group.pkl")
joblib.dump(FEATURES, "models/feature_list.pkl")

print("Models saved successfully for real-time deployment.")
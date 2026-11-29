# An Integrated Framework for Intrusion Prevention, Detection, and Adaptive Response with a Laboratory Live-Traffic Demonstration

> **Paper:** Gole P., Shrivastava S., Singh K., Patel K., Bharti U. and Bajaj D. (2026). *An Integrated Framework for Intrusion Prevention, Detection, and Adaptive Response with a Laboratory Live-Traffic Demonstration.* Frontiers in Computer Science.  
> **Affiliation:** Department of Computer Science, Shaheed Rajguru College of Applied Sciences for Women, University of Delhi, New Delhi, India  
> **Correspondence:** Deepali Bajaj · deepali.bajaj@rajguru.du.ac.in

Official code repository for **H-IPDRS** (*Hierarchical Intrusion Prevention, Detection, and Response System*), an explainable framework for multi-dataset learning and integrated prevention, detection, and response:

1. **Adaptive IPS** — Calibrated Random Forest classifier with an offline false-positive-rate-constrained threshold and SHapley Additive exPlanations (SHAP)-based risk explanation, achieving precision, recall, and FPR of **99.59%, 99.09%, and 0.93%** respectively.
2. **Hierarchical IDS** — Three-level classification architecture trained on balanced data fused from NSL-KDD, UNSW-NB15, and CICIDS2017, with optimised feature engineering:
   - *Level 1*: Binary (benign vs. attack) ensemble (`XGBClassifier` + `LGBMClassifier` soft vote)
   - *Level 2*: 6-class attack-group identification (`RandomForestClassifier`, top-$K$ routing)
   - *Level 3*: Per-group fine-grained attack-type classifiers (`XGBClassifier`, 63 unified classes) — **Top-3 end-to-end accuracy of 97.63%**
3. **Intrusion Response System (IRS)** — Contextual bandit formulated as a Double Deep Q-Network (DQN) with Prioritised Experience Replay (discount factor γ = 0), selecting mitigation actions via a cost-aware multi-objective reward function — **average reward 4.240 across five seeds**.
4. **Full Pipeline Evaluation** — `IPS → IDS → IRS`, forwarding only **0.62%** of evaluated flows to the IDS stage; achieves **99.57% detection rate** and **1.07% false positive rate** in the full-pipeline evaluation.
5. **Laboratory Live-Traffic Demonstration** — End-to-end operation verified using scripted live-attack traffic in an isolated network (`dashboard/` + `live_demo/`).
6. **Cross-Dataset Evaluation (LODO)** — Leave-One-Dataset-Out evaluation across NSL-KDD, UNSW-NB15, and CICIDS2017.

---

## Abstract

> With the increasing sophistication and diversity of cyber-attacks, defensive systems must provide robust detection, explainable prevention, and cost-aware response. However, many existing intrusion detection solutions rely on single-dataset evaluation, static blocking and mitigation strategies. In this paper, we propose the Hierarchical Intrusion Prevention, Detection, and Response System (H-IPDRS), an explainable framework for multi-dataset learning and integrated prevention, detection and response. The framework first incorporates an intrusion prevention system based on a calibrated Random Forest classifier with an offline false-positive-rate-constrained threshold and SHapley Additive exPlanations (SHAP)-based risk explanation, achieving a precision, recall, and false positive rate of 99.59%, 99.09%, and 0.93%, respectively. Subsequently, the intrusion detection component integrates balanced data fusion from NSL-KDD, UNSW-NB15, and CICIDS2017, followed by optimised feature engineering and a three-level classification architecture for benign vs attack classification, attack group identification, and fine-grained attack classification. An end-to-end accuracy of 97.63% is achieved with Top-3 hierarchical evaluation across 63 unified attack classes. Finally, H-IPDRS incorporates a response module formulated as a contextual bandit (discount factor 0), whose action values are learned by a Double Deep Q-Network with Prioritised Experience Replay, to select mitigation actions using a cost-aware multi-objective reward function, achieving an average reward of 4.240 across five seeds. In the full-pipeline evaluation, the system achieves a 99.57% detection rate and a 1.07% false positive rate while forwarding only 0.62% of evaluated flows to the intrusion detection stage. This is slightly worse than the standalone IDS (99.75% and 0.74%), so the pipeline is a workload-reduction strategy rather than an accuracy improvement. A laboratory demonstration using scripted live-attack traffic in an isolated network illustrates the end-to-end operation of H-IPDRS. This demonstrates feasibility rather than serving as a performance benchmark.

---

## Repository Layout

```text
H-IPDRS/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── notebooks/
│   └── hipdrs_experiments.ipynb      # Full end-to-end experimental notebook
├── dashboard/                        # Flask/JS live monitoring dashboard (NetGuard AI)
│   ├── app.py                        #   Flask backend & API routes
│   ├── config.py                     #   Lab network configuration (interface, IPs, timeouts)
│   ├── run_netguard.py               #   Unified launcher: starts IPS→IDS→IRS→Dashboard
│   ├── reset_logs.py                 #   Log-file reset utility
│   ├── register_capture.py           #   Packet capture registration helper
│   ├── static/                       #   JS (script.js) and CSS (style.css)
│   └── templates/index.html          #   Dashboard HTML template
├── live_demo/                        # Real-time H-IPDRS runtime scripts
│   ├── IPS_REAL_TIME.py              #   Live IPS packet capture + blocking
│   ├── IDS_REAL_TIME.py              #   Live hierarchical IDS inference
│   ├── IRS_REAL_TIME.py              #   Live DQN response agent
│   ├── IPS.py                        #   IPS inference module (offline)
│   ├── IDS.py                        #   IDS inference module (offline)
│   └── IRS.py                        #   IRS inference module (offline)
├── data/                             # Raw datasets — see Section 2 below
├── models/                           # Trained model files — see Section 5 below
└── results/                          # Small result tables (.csv/.json) and figures (.png/.pdf)
```

> **Note:** Raw datasets (`data/`) and trained model binaries (`models/*.pkl`, `models/*.pth`) are excluded from Git due to size limits and dataset licensing. See instructions below to obtain them.

---

## 1. Environment Setup

Tested with **Python 3.13.15** (see `requirements.txt` and Table S9):

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

For the live dashboard (`dashboard/run_netguard.py`) Scapy packet capture also needs `flask`:
```bash
pip install flask scapy
```

---

## 2. Datasets (Download & Placement)

Download the three public benchmark datasets from their official sources (subject to their respective licences):

1. **NSL-KDD** — Canadian Institute for Cybersecurity (UNB):  
   <https://www.unb.ca/cic/datasets/nsl.html>
2. **UNSW-NB15** — UNSW Canberra Cyber Range Lab:  
   <https://research.unsw.edu.au/projects/unsw-nb15-dataset>
3. **CICIDS2017** — Canadian Institute for Cybersecurity (UNB) (`MachineLearningCSV` / `TrafficLabelling` CSVs):  
   <https://www.unb.ca/cic/datasets/ids-2017.html>

Place the extracted files under `data/` at the repository root using this exact layout:

```text
data/
├── nsl_kdd/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
├── unsw_nb15/
│   ├── UNSW_NB15_training-set.csv
│   └── UNSW_NB15_testing-set.csv
└── cicids2017/
    └── *.pcap_ISCX.csv    # CICIDS2017 traffic label CSVs
```

---

## 3. Running the Experiments (`notebooks/hipdrs_experiments.ipynb`)

Open and execute `notebooks/hipdrs_experiments.ipynb` **in order from top to bottom**. The configuration cell at the top automatically resolves `ROOT_DIR` to the repository root and sets `DATA_DIR = "data"`, `MODELS_DIR = "models"`, and `RESULTS_DIR = "results"`.

| Notebook Section | What It Runs | Paper Outputs |
|---|---|---|
| **1. Data Fusion and Balancing** | Loads NSL-KDD, UNSW-NB15, and CICIDS2017; deduplicates and equalises sample counts across sources | `data/balanced_ids_dataset.csv`, `results/class_counts_by_dataset.csv` |
| **2. Preprocessing** | Stratified 80/20 split *before* train-only oversampling, Winsorized clipping, RobustScaler, SelectKBest (K=80) | `data/balanced_ids_preprocessed_{train,test}.csv`, `models/preproc_objects.pkl` |
| **3. Hierarchical IDS** | Trains Level 1 binary ensemble, Level 2 group RF, and Level 3 per-group XGBoost models | Tables 3 & 5; saves `models/*.pkl` |
| **4. IDS Metrics & Flat Baselines** | Evaluates Top-K routing, 63-class flat RF & XGBoost baselines, MCC, FPR, and publication figures | Tables 3, 4, 5, 6; Figs. 4–7 in `results/` |
| **5. Adaptive IPS** | Runs Original IPS plus v2 (deduplicated split-before-oversampling) and v3 (natural duplicates preserved) sensitivity runs | Table S10; `models/final_adaptive_ips*.pkl` |
| **6. Intrusion Response (IRS)** | Trains DQN + PER across seeds 0–4, compares against rule/Bayes baselines, runs reward sensitivity | IRS reward & baseline tables; `models/idrs_*.pth` |
| **7. End-to-End H-IPDRS Pipeline** | Evaluates full `IPS -> IDS -> IRS` pipeline (`full_eval_split` and `clean_no_train_overlap`) and exports deployable bundle | Table 7; `models/hipdrs_bundle.pkl`, `results/hipdrs_end_to_end_results.csv` |
| **8. LODO Cross-Dataset Evaluation** | Leave-One-Dataset-Out evaluation, source-identity probe, duplicate audit, and publication figures | LODO tables & `results/lodo_*.{png,pdf}` |
| **9. Summary Tables & Environment** | Generates Table 1c, Table S9 package/feature audit, and Wilson 95% CIs | `results/table_1c_group_by_dataset_test.csv` |

---

## 4. Random Seeds & Reproducibility

- **Global seed (`SEED = 42`)**: Used for dataset balancing, stratified train/test splitting, train-only oversampling, `RandomForestClassifier`, `XGBClassifier(..., random_state=42)` (Level 1, Level 3, and flat 63-class baselines), Adaptive IPS (`v1`, `v2`, `v3`), and LODO splits.
- **IRS DQN seeds (`SEEDS = [0, 1, 2, 3, 4]`)**: Five independent training seeds are evaluated for mean ± std reward and one-sample *t*-tests against deterministic baselines.

---

## 5. Pre-Trained Models

Trained model checkpoints (`.pkl` and `.pth`, including `hipdrs_bundle.pkl`, Level 1–3 IDS models, `final_adaptive_ips*.pkl`, and `idrs_primary_model.pth`) are large files excluded from Git. Download them from the **GitHub Releases** page:

<https://github.com/Ladyunicorn560/H-IPDRS/releases>

Extract the downloaded archive into `models/` at the repository root before running inference or Sections 4–7 without retraining.

---

## 6. Running the Live Dashboard (NetGuard AI)

The `dashboard/` folder contains the full **NetGuard AI** Flask web dashboard for real-time monitoring. The `live_demo/` folder contains the real-time runtime scripts.

**Quick start (all components together):**
```bash
cd dashboard
# Edit config.py first: set your network interface and lab IP addresses
python run_netguard.py           # Starts IPS→IDS→IRS→Dashboard (needs Admin for packet capture)
# Then open http://127.0.0.1:5000 in your browser
```

**Dashboard-only mode** (no live packet capture, uses logged data):
```bash
python run_netguard.py --dashboard-only
```

> [!IMPORTANT]
> `IPS_REAL_TIME.py` and `IDS_REAL_TIME.py` require **Administrator / root** privileges for Scapy packet capture. Edit `dashboard/config.py` to set your network interface (`INTERFACE`) and trusted/attacker IP ranges before running.

---

## 7. Ethical & Safety Notice (Traffic-Generation Scripts)

The Kali Linux traffic-generation / attack scripts used to stimulate the live laboratory testbed are **not released for safety reasons** to prevent misuse on unauthorised networks. The `live_demo/` scripts are intended for use **only in isolated laboratory networks** that you own and control.

---

## Citation & Licence

If you use this code or the trained models in your research, please cite:

```bibtex
@article{gole2026hipdrs,
  title   = {An Integrated Framework for Intrusion Prevention, Detection, and Adaptive Response
             with a Laboratory Live-Traffic Demonstration},
  author  = {Gole, Pushkar and Shrivastava, Shiksha and Singh, Kalash and Patel, Kriti
             and Bharti, Urmil and Bajaj, Deepali},
  journal = {Frontiers in Computer Science},
  year    = {2026},
  note    = {Shaheed Rajguru College of Applied Sciences for Women, University of Delhi}
}
```

This repository is released under the [MIT License](LICENSE).

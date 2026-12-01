import os
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = ROOT_DIR / "datasets" / "sampled_dataset.csv"
FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

TREE_SHAP_SAMPLES = 1000
MLP_SHAP_SAMPLES = 100
RUN_FULL_1000_MLP_SHAP = os.environ.get("MLP_FULL_1000", "0") == "1"

cols_to_drop = [
    "Unnamed: 0",
    "Flow ID",
    " Source IP",
    " Source Port",
    " Destination IP",
    " Destination Port",
    " Timestamp",
    "SimillarHTTP",
    " Inbound",
    " Fwd Header Length.1",
]

# 1. Wczytanie próbki CIC-DDoS2019 i podział na zbiory train/test
full_df = pd.read_csv(FILE_PATH, low_memory=False)
X_raw = full_df.drop(columns=cols_to_drop + [" Label"], errors="ignore")
y_raw = full_df[" Label"]
y_binary = np.where(y_raw.str.upper().str.contains("BENIGN"), 0, 1)

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw,
    y_binary,
    test_size=0.2,
    stratify=y_binary,
    random_state=18,
)

# 2. Kodowanie OHE, naprawa wartości +/-inf oraz standaryzacja dla MLP
X_train_encoded = pd.get_dummies(X_train_raw)
X_test_encoded = pd.get_dummies(X_test_raw).reindex(columns=X_train_encoded.columns, fill_value=0)

X_train = X_train_encoded.astype("float32")
X_test = X_test_encoded.astype("float32")

X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

X_train_clean = X_train.fillna(0)
X_test_clean = X_test.fillna(0)

scaler = StandardScaler()
X_train_mlp = pd.DataFrame(
    scaler.fit_transform(X_train_clean),
    columns=X_train.columns,
    index=X_train.index,
)
X_test_mlp = pd.DataFrame(
    scaler.transform(X_test_clean),
    columns=X_test.columns,
    index=X_test.index,
)

# 3a. Trening modelu - XGBoost
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train, y_train)

# 3b. Trening modelu - Random Forest
rf_model = RandomForestClassifier(
    n_estimators=50, random_state=18, class_weight="balanced", n_jobs=-1
)
rf_model.fit(X_train_clean, y_train)

# 3c. Trening modelu - MLP
mlp_model = MLPClassifier(
    hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True
)
mlp_model.fit(X_train_mlp, y_train)

# 4. Ewaluacja modeli i zapis macierzy pomyłek
models_eval = [
    ("XGBoost", xgb_model, X_test, "confusion_matrix_11_xgb_cic.png"),
    ("Random Forest", rf_model, X_test_clean, "confusion_matrix_11_rf_cic.png"),
    ("MLP", mlp_model, X_test_mlp, "confusion_matrix_11_mlp_cic.png"),
]
class_labels = ["BENIGN (0)", "Attack (1)"]

fig_all, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_eval, cm_file) in zip(axes, models_eval):
    y_pred = m_obj.predict(X_eval)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"\n--- {m_name} (CIC-DDoS2019) ---")
    print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")
    print(classification_report(y_test, y_pred, target_names=class_labels, digits=6))

    fig_single, ax_single = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels).plot(
        cmap="Blues", ax=ax_single, values_format="d"
    )
    ax_single.set_title(f"Macierz pomyłek - {m_name} (CIC-DDoS2019)")
    fig_single.tight_layout()
    fig_single.savefig(FIGURES_DIR / cm_file, bbox_inches="tight", dpi=300)
    plt.close(fig_single)

    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels).plot(
        cmap="Blues", ax=ax, values_format="d", colorbar=False
    )
    ax.set_title(f"{m_name} (CIC-DDoS2019)")

fig_all.tight_layout()
fig_all.savefig(FIGURES_DIR / "confusion_matrix_11_baseline_cic.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_all)

X_sample_xgb = X_test.iloc[:TREE_SHAP_SAMPLES]
X_sample_rf = X_test_clean.iloc[:TREE_SHAP_SAMPLES]
X_sample_mlp = X_test_mlp.iloc[:MLP_SHAP_SAMPLES]

# 5a. Globalny SHAP - XGBoost
print(f"\nObliczanie globalnego SHAP dla XGBoost (N={TREE_SHAP_SAMPLES})...")
t0_xgb = time.perf_counter()
explainer_xgb = shap.TreeExplainer(xgb_model.get_booster())
shap_values_xgb = explainer_xgb.shap_values(X_sample_xgb)
t_xgb_shap = time.perf_counter() - t0_xgb

plt.close("all")
shap.summary_plot(shap_values_xgb, X_sample_xgb, show=False)
plt.title("Globalny SHAP - XGBoost (CIC-DDoS2019)", pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_global.png", bbox_inches="tight", dpi=300)
plt.savefig(FIGURES_DIR / "shap_global_11_xgb.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

# 5b. Globalny SHAP - Random Forest
print(f"Obliczanie globalnego SHAP dla Random Forest (N={TREE_SHAP_SAMPLES})...")
t0_rf = time.perf_counter()
explainer_rf = shap.TreeExplainer(rf_model)
shap_values_rf_raw = explainer_rf.shap_values(X_sample_rf, check_additivity=False)
if isinstance(shap_values_rf_raw, list):
    shap_values_rf = shap_values_rf_raw[1]
elif getattr(shap_values_rf_raw, "ndim", 0) == 3:
    shap_values_rf = shap_values_rf_raw[:, :, 1]
else:
    shap_values_rf = shap_values_rf_raw
t_rf_shap = time.perf_counter() - t0_rf

plt.close("all")
shap.summary_plot(shap_values_rf, X_sample_rf, show=False)
plt.title("Globalny SHAP - Random Forest (CIC-DDoS2019)", pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_global_11_rf.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

# 5c. Globalny SHAP - MLP
print(f"Obliczanie globalnego SHAP dla MLP (N={MLP_SHAP_SAMPLES})...")
feature_cols = X_train.columns


def predict_mlp_attack(x_arr):
    return mlp_model.predict_proba(pd.DataFrame(x_arr, columns=feature_cols))[:, 1]


t0_mlp = time.perf_counter()
bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)), random_state=18), 20)
explainer_mlp = shap.KernelExplainer(predict_mlp_attack, bg_mlp)
shap_values_mlp = explainer_mlp.shap_values(X_sample_mlp, nsamples=100, silent=True)
t_mlp_shap = time.perf_counter() - t0_mlp

plt.close("all")
shap.summary_plot(shap_values_mlp, X_sample_mlp, show=False)
plt.title(f"Globalny SHAP - MLP (CIC-DDoS2019, N={MLP_SHAP_SAMPLES})", pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_global_11_mlp.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

# 5d. Podsumowanie czasu generowania SHAP
xgb_ms = (t_xgb_shap / TREE_SHAP_SAMPLES) * 1000
rf_ms = (t_rf_shap / TREE_SHAP_SAMPLES) * 1000
mlp_ms = (t_mlp_shap / MLP_SHAP_SAMPLES) * 1000

print("\nCzas generowania wyjaśnień globalnych SHAP (CIC-DDoS2019):")
print(f"  XGBoost (TreeExplainer, N={TREE_SHAP_SAMPLES})       : {t_xgb_shap:7.2f} s ({xgb_ms:6.2f} ms/próbkę)")
print(f"  Random Forest (TreeExplainer, N={TREE_SHAP_SAMPLES}) : {t_rf_shap:7.2f} s ({rf_ms:6.2f} ms/próbkę)")
print(f"  MLP (KernelExplainer, N={MLP_SHAP_SAMPLES:<4})         : {t_mlp_shap:7.2f} s ({mlp_ms:6.2f} ms/próbkę)")

if RUN_FULL_1000_MLP_SHAP:
    X_sample_mlp_full = X_test_mlp.iloc[:TREE_SHAP_SAMPLES]
    t0_mlp_full = time.perf_counter()
    shap_values_mlp_full = explainer_mlp.shap_values(X_sample_mlp_full, nsamples=100, silent=True)
    t_mlp_full = time.perf_counter() - t0_mlp_full
    print(f"  MLP (KernelExplainer, N={TREE_SHAP_SAMPLES})       : {t_mlp_full:7.2f} s")
    plt.close("all")
    shap.summary_plot(shap_values_mlp_full, X_sample_mlp_full, show=False)
    plt.title(f"Globalny SHAP - MLP (CIC-DDoS2019, N={TREE_SHAP_SAMPLES})", pad=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_global_11_mlp_1000.png", bbox_inches="tight", dpi=300)
    plt.show()
    plt.close("all")

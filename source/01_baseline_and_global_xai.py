import os
from pathlib import Path
import time

import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets"
FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

TREE_SHAP_SAMPLES = 1000
MLP_SHAP_SAMPLES = 100
RUN_FULL_1000_MLP_SHAP = os.environ.get("MLP_FULL_1000", "0") == "1"

# 1. Wczytanie danych UNSW-NB15 (pełny zestaw cech wraz z TTL)
train_df = pd.read_csv(DATA_DIR / "UNSW_NB15_training-set.csv")
test_df = pd.read_csv(DATA_DIR / "UNSW_NB15_testing-set.csv")

cols_to_drop = ["label", "attack_cat", "id"]
X_train = train_df.drop(columns=cols_to_drop, errors="ignore")
y_train = train_df["label"]
X_test = test_df.drop(columns=cols_to_drop, errors="ignore")
y_test = test_df["label"]

# 2. Kodowanie OHE i standaryzacja cech dla MLP
X_train_encoded = pd.get_dummies(X_train).astype("float32")
X_test_encoded = (
    pd.get_dummies(X_test)
    .reindex(columns=X_train_encoded.columns, fill_value=0)
    .astype("float32")
)

scaler = StandardScaler()
X_train_mlp = pd.DataFrame(
    scaler.fit_transform(X_train_encoded.fillna(0)),
    columns=X_train_encoded.columns,
    index=X_train_encoded.index,
)
X_test_mlp = pd.DataFrame(
    scaler.transform(X_test_encoded.fillna(0)),
    columns=X_test_encoded.columns,
    index=X_test_encoded.index,
)

# 3a. Trening modelu bazowego - XGBoost
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train_encoded, y_train)

# 3b. Trening modelu bazowego - Random Forest
rf_model = RandomForestClassifier(
    n_estimators=50, random_state=18, class_weight="balanced", n_jobs=-1
)
rf_model.fit(X_train_encoded, y_train)

# 3c. Trening modelu bazowego - MLP
mlp_model = MLPClassifier(
    hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True
)
mlp_model.fit(X_train_mlp, y_train)

# 4. Ewaluacja modeli i zapis macierzy pomyłek
models_eval = [
    ("XGBoost", xgb_model, X_test_encoded, "confusion_matrix_01_xgb_unsw.png"),
    ("Random Forest", rf_model, X_test_encoded, "confusion_matrix_01_rf_unsw.png"),
    ("MLP", mlp_model, X_test_mlp, "confusion_matrix_01_mlp_unsw.png"),
]
class_labels = ["Normal (0)", "Attack (1)"]

fig_all, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_eval, cm_file) in zip(axes, models_eval):
    y_pred = m_obj.predict(X_eval)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"\n--- {m_name} (UNSW-NB15 baseline) ---")
    print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")
    print(classification_report(y_test, y_pred, target_names=class_labels, digits=4))

    fig_single, ax_single = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels).plot(
        cmap="Blues", ax=ax_single, values_format="d"
    )
    ax_single.set_title(f"Macierz pomyłek - {m_name} Baseline (UNSW-NB15)")
    fig_single.tight_layout()
    fig_single.savefig(FIGURES_DIR / cm_file, bbox_inches="tight", dpi=300)
    plt.close(fig_single)

    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels).plot(
        cmap="Blues", ax=ax, values_format="d", colorbar=False
    )
    ax.set_title(f"{m_name} (Baseline UNSW-NB15)")

fig_all.tight_layout()
fig_all.savefig(FIGURES_DIR / "confusion_matrix_01_baseline_unsw.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_all)

X_sample_tree = X_test_encoded.sample(n=TREE_SHAP_SAMPLES, random_state=18)
X_sample_mlp = X_test_mlp.sample(n=MLP_SHAP_SAMPLES, random_state=18)

# 5a. Globalny SHAP - XGBoost
print(f"\nObliczanie globalnego SHAP dla XGBoost (N={TREE_SHAP_SAMPLES})...")
t0_xgb = time.perf_counter()
explainer_xgb = shap.TreeExplainer(xgb_model.get_booster())
shap_values_xgb = explainer_xgb.shap_values(X_sample_tree)
t_xgb_shap = time.perf_counter() - t0_xgb

plt.close("all")
shap.summary_plot(shap_values_xgb, X_sample_tree, show=False)
plt.title("Globalny SHAP - XGBoost (UNSW-NB15 Baseline)", pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_global.png", bbox_inches="tight", dpi=300)
plt.savefig(FIGURES_DIR / "shap_global_01_xgb.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

# 5b. Globalny SHAP - Random Forest
print(f"Obliczanie globalnego SHAP dla Random Forest (N={TREE_SHAP_SAMPLES})...")
t0_rf = time.perf_counter()
explainer_rf = shap.TreeExplainer(rf_model)
shap_values_rf_raw = explainer_rf.shap_values(X_sample_tree, check_additivity=False)
if isinstance(shap_values_rf_raw, list):
    shap_values_rf = shap_values_rf_raw[1]
elif getattr(shap_values_rf_raw, "ndim", 0) == 3:
    shap_values_rf = shap_values_rf_raw[:, :, 1]
else:
    shap_values_rf = shap_values_rf_raw
t_rf_shap = time.perf_counter() - t0_rf

plt.close("all")
shap.summary_plot(shap_values_rf, X_sample_tree, show=False)
plt.title("Globalny SHAP - Random Forest (UNSW-NB15 Baseline)", pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_global_01_rf.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

# 5c. Globalny SHAP - MLP
print(f"Obliczanie globalnego SHAP dla MLP (N={MLP_SHAP_SAMPLES})...")
feature_cols = X_train_encoded.columns


def predict_mlp_attack(x_arr):
    return mlp_model.predict_proba(pd.DataFrame(x_arr, columns=feature_cols))[:, 1]


t0_mlp = time.perf_counter()
bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)), random_state=18), 20)
explainer_mlp = shap.KernelExplainer(predict_mlp_attack, bg_mlp)
shap_values_mlp = explainer_mlp.shap_values(X_sample_mlp, nsamples=100, silent=True)
t_mlp_shap = time.perf_counter() - t0_mlp

plt.close("all")
shap.summary_plot(shap_values_mlp, X_sample_mlp, show=False)
plt.title(f"Globalny SHAP - MLP (UNSW-NB15 Baseline, N={MLP_SHAP_SAMPLES})", pad=15)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "shap_global_01_mlp.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

# 5d. Podsumowanie czasu generowania SHAP
xgb_ms = (t_xgb_shap / TREE_SHAP_SAMPLES) * 1000
rf_ms = (t_rf_shap / TREE_SHAP_SAMPLES) * 1000
mlp_ms = (t_mlp_shap / MLP_SHAP_SAMPLES) * 1000

print("\nCzas generowania wyjaśnień globalnych SHAP:")
print(f"  XGBoost (TreeExplainer, N={TREE_SHAP_SAMPLES})       : {t_xgb_shap:7.2f} s ({xgb_ms:6.2f} ms/próbkę)")
print(f"  Random Forest (TreeExplainer, N={TREE_SHAP_SAMPLES}) : {t_rf_shap:7.2f} s ({rf_ms:6.2f} ms/próbkę)")
print(f"  MLP (KernelExplainer, N={MLP_SHAP_SAMPLES:<4})         : {t_mlp_shap:7.2f} s ({mlp_ms:6.2f} ms/próbkę)")

if RUN_FULL_1000_MLP_SHAP:
    X_sample_mlp_full = X_test_mlp.sample(n=TREE_SHAP_SAMPLES, random_state=18)
    t0_mlp_full = time.perf_counter()
    shap_values_mlp_full = explainer_mlp.shap_values(X_sample_mlp_full, nsamples=100, silent=True)
    t_mlp_full = time.perf_counter() - t0_mlp_full
    print(f"  MLP (KernelExplainer, N={TREE_SHAP_SAMPLES})       : {t_mlp_full:7.2f} s")
    plt.close("all")
    shap.summary_plot(shap_values_mlp_full, X_sample_mlp_full, show=False)
    plt.title(f"Globalny SHAP - MLP (UNSW-NB15 Baseline, N={TREE_SHAP_SAMPLES})", pad=15)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_global_01_mlp_1000.png", bbox_inches="tight", dpi=300)
    plt.show()
    plt.close("all")

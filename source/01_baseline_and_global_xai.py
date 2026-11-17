import os
import time
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# Konfiguracja rozmiaru próbki SHAP:
# Dla modeli drzewiastych (XGBoost, Random Forest) działa szybki TreeExplainer w C++ (N=1000).
# Dla sieci neuronowej MLP konieczny jest model-agnostyczny KernelExplainer (złożoność O(N * M * K)),
# dlatego domyślnie używana jest próbka N=100, a zmiana flagi poniżej na True (lub zmienna
# środowiskowa MLP_FULL_1000=1) uruchamia również pełny, nieoptymalny przebieg N=1000.
TREE_SHAP_SAMPLES = 1000
MLP_SHAP_SAMPLES = 100
RUN_FULL_1000_MLP_SHAP = os.environ.get("MLP_FULL_1000", "0") == "1"

# 1. Wczytanie pełnych danych UNSW-NB15 (bez usuwania sttl!)
train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\UNSW_NB15_training-set.csv")
test_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\UNSW_NB15_testing-set.csv")

cols_to_drop = ["label", "attack_cat", "id"]
X_train = train_df.drop(columns=cols_to_drop, errors="ignore")
y_train = train_df["label"]
X_test = test_df.drop(columns=cols_to_drop, errors="ignore")
y_test = test_df["label"]

# 2. Preprocesing (One-Hot Encoding + Standaryzacja dla MLP)
X_train_encoded = pd.get_dummies(X_train)
X_test_encoded = pd.get_dummies(X_test).reindex(columns=X_train_encoded.columns, fill_value=0)
X_train_encoded = X_train_encoded.astype('float32')
X_test_encoded = X_test_encoded.astype('float32')

scaler = StandardScaler()
X_train_mlp = pd.DataFrame(
    scaler.fit_transform(X_train_encoded.fillna(0)),
    columns=X_train_encoded.columns,
    index=X_train_encoded.index
)
X_test_mlp = pd.DataFrame(
    scaler.transform(X_test_encoded.fillna(0)),
    columns=X_test_encoded.columns,
    index=X_test_encoded.index
)

# 3a. Trening modelu bazowego - XGBoost
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train_encoded, y_train)

# 3b. Trening modelu bazowego - Random Forest
rf_model = RandomForestClassifier(n_estimators=50, random_state=18, class_weight='balanced', n_jobs=-1)
rf_model.fit(X_train_encoded, y_train)

# 3c. Trening modelu bazowego - MLP (Sieć neuronowa)
mlp_model = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True)
mlp_model.fit(X_train_mlp, y_train)

# 4. Weryfikacja modeli - Macierze pomyłek (XGBoost, Random Forest, MLP)
models_eval = [
    ("XGBoost", xgb_model, X_test_encoded, "confusion_matrix_01_xgb_unsw.png"),
    ("Random Forest", rf_model, X_test_encoded, "confusion_matrix_01_rf_unsw.png"),
    ("MLP", mlp_model, X_test_mlp, "confusion_matrix_01_mlp_unsw.png"),
]

fig_all, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_eval, cm_file) in zip(axes, models_eval):
    y_pred = m_obj.predict(X_eval)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"\n=== MACIERZ POMYŁEK (01 Baseline UNSW-NB15 - {m_name}) ===")
    print(cm)
    print(f"TN (Normal -> Normal): {tn} | FP (Normal -> Attack): {fp}")
    print(f"FN (Attack -> Normal): {fn} | TP (Attack -> Attack): {tp}")
    print("\nRaport klasyfikacji:")
    print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Attack (1)"], digits=4))

    # Zapis pojedynczej macierzy pomyłek
    fig_single, ax_single = plt.subplots(figsize=(6, 5))
    disp_single = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Attack (1)"])
    disp_single.plot(cmap="Blues", ax=ax_single, values_format="d")
    ax_single.set_title(f"Macierz pomyłek - {m_name} Baseline (UNSW-NB15)")
    fig_single.tight_layout()
    fig_single.savefig(cm_file, bbox_inches='tight', dpi=300)
    plt.close(fig_single)

    # Rysowanie na wspólnym wykresie 1x3
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Attack (1)"])
    disp.plot(cmap="Blues", ax=ax, values_format="d", colorbar=False)
    ax.set_title(f"{m_name} (Baseline UNSW-NB15)")

fig_all.tight_layout()
fig_all.savefig("confusion_matrix_01_baseline_unsw.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_all)

# Przygotowanie próbek do globalnego SHAP (z tym samym ziarnem losowości)
X_sample_tree = X_test_encoded.sample(n=TREE_SHAP_SAMPLES, random_state=18)
X_sample_mlp_opt = X_test_mlp.sample(n=MLP_SHAP_SAMPLES, random_state=18)

# 5a. Generowanie globalnego SHAP - XGBoost (TreeExplainer, N=1000)
print(f"\nGenerowanie globalnego SHAP dla XGBoost (TreeExplainer, N={TREE_SHAP_SAMPLES})...")
t0_xgb = time.perf_counter()
explainer_xgb = shap.TreeExplainer(xgb_model.get_booster())
shap_values_xgb = explainer_xgb.shap_values(X_sample_tree)
t_xgb_shap = time.perf_counter() - t0_xgb

plt.close('all')
shap.summary_plot(shap_values_xgb, X_sample_tree, show=False)
plt.title("Globalny SHAP - XGBoost (UNSW-NB15 Baseline)", pad=15)
plt.tight_layout()
plt.savefig("shap_global.png", bbox_inches='tight', dpi=300)
plt.savefig("shap_global_01_xgb.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

# 5b. Generowanie globalnego SHAP - Random Forest (TreeExplainer, N=1000)
print(f"Generowanie globalnego SHAP dla Random Forest (TreeExplainer, N={TREE_SHAP_SAMPLES})...")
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

plt.close('all')
shap.summary_plot(shap_values_rf, X_sample_tree, show=False)
plt.title("Globalny SHAP - Random Forest (UNSW-NB15 Baseline)", pad=15)
plt.tight_layout()
plt.savefig("shap_global_01_rf.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

# 5c. Generowanie globalnego SHAP - MLP (KernelExplainer, próbka zoptymalizowana N=100)
print(f"Generowanie globalnego SHAP dla MLP (KernelExplainer, N={MLP_SHAP_SAMPLES})...")
t0_mlp = time.perf_counter()
bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)), random_state=18), 20)
explainer_mlp = shap.KernelExplainer(lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train_encoded.columns))[:, 1], bg_mlp)
shap_values_mlp = explainer_mlp.shap_values(X_sample_mlp_opt, nsamples=100, silent=True)
t_mlp_shap = time.perf_counter() - t0_mlp

plt.close('all')
shap.summary_plot(shap_values_mlp, X_sample_mlp_opt, show=False)
plt.title(f"Globalny SHAP - MLP (UNSW-NB15 Baseline, N={MLP_SHAP_SAMPLES})", pad=15)
plt.tight_layout()
plt.savefig("shap_global_01_mlp.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

# 5d. Analiza wydajności SHAP (Uzasadnienie mniejszej próbki dla MLP w pracy inżynierskiej)
xgb_ms_per_sample = (t_xgb_shap / TREE_SHAP_SAMPLES) * 1000
rf_ms_per_sample = (t_rf_shap / TREE_SHAP_SAMPLES) * 1000
mlp_ms_per_sample = (t_mlp_shap / MLP_SHAP_SAMPLES) * 1000
est_mlp_1000_s = (mlp_ms_per_sample * TREE_SHAP_SAMPLES) / 1000

print("\n=== PORÓWNANIE WYDAJNOŚCI GLOBALNEGO SHAP (UZASADNIENIE DOBORU PRÓBKI) ===")
print(f"1. XGBoost (TreeExplainer)       : {t_xgb_shap:7.2f} s dla N={TREE_SHAP_SAMPLES} ({xgb_ms_per_sample:6.2f} ms/próbkę)")
print(f"2. Random Forest (TreeExplainer) : {t_rf_shap:7.2f} s dla N={TREE_SHAP_SAMPLES} ({rf_ms_per_sample:6.2f} ms/próbkę)")
print(f"3. MLP (KernelExplainer, N={MLP_SHAP_SAMPLES:<3}) : {t_mlp_shap:7.2f} s dla N={MLP_SHAP_SAMPLES}  ({mlp_ms_per_sample:6.2f} ms/próbkę)")
print(f"   -> [UWAGA WYDAJNOŚCIOWA] Narzut KernelExplainer względem XGB TreeExplainer: {mlp_ms_per_sample / max(xgb_ms_per_sample, 1e-6):.1f}x wolniej na próbkę!")
print(f"   -> Estymowany czas MLP (KernelExplainer) dla pełnego N={TREE_SHAP_SAMPLES}: ~{est_mlp_1000_s:.1f} s (~{est_mlp_1000_s/60:.1f} min).")

if RUN_FULL_1000_MLP_SHAP:
    print(f"\n[TRYB PEŁNY N=1000] Uruchamianie nieoptymalnego KernelExplainer dla MLP na N={TREE_SHAP_SAMPLES} próbkach...")
    X_sample_mlp_full = X_test_mlp.sample(n=TREE_SHAP_SAMPLES, random_state=18)
    t0_mlp_full = time.perf_counter()
    shap_values_mlp_full = explainer_mlp.shap_values(X_sample_mlp_full, nsamples=100, silent=True)
    t_mlp_full = time.perf_counter() - t0_mlp_full
    print(f"[WYNIK N=1000] Czas MLP KernelExplainer (N={TREE_SHAP_SAMPLES}): {t_mlp_full:.2f} s (degradacja czasu wykonania!)")
    plt.close('all')
    shap.summary_plot(shap_values_mlp_full, X_sample_mlp_full, show=False)
    plt.title(f"Globalny SHAP - MLP (UNSW-NB15 Baseline, N={TREE_SHAP_SAMPLES})", pad=15)
    plt.tight_layout()
    plt.savefig("shap_global_01_mlp_1000.png", bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')

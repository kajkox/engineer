import os
import time
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import shap
import matplotlib.pyplot as plt

# Konfiguracja rozmiaru próbki SHAP:
# Dla modeli drzewiastych (XGBoost, Random Forest) działa szybki TreeExplainer w C++ (N=1000).
# Dla sieci neuronowej MLP konieczny jest model-agnostyczny KernelExplainer (złożoność O(N * M * K)),
# dlatego domyślnie używana jest próbka N=100, a zmiana flagi poniżej na True (lub zmienna
# środowiskowa MLP_FULL_1000=1) uruchamia również pełny, nieoptymalny przebieg N=1000.
TREE_SHAP_SAMPLES = 1000
MLP_SHAP_SAMPLES = 100
RUN_FULL_1000_MLP_SHAP = os.environ.get("MLP_FULL_1000", "0") == "1"

# Ścieżka do pliku z danymi CiC-DDoS2019 (próbkowany zbiór)
FILE_PATH = "C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\sampled_dataset.csv"

# Wypierdalanie kolumn które mogą podpowiadać modelowi
cols_to_drop = [
    "Unnamed: 0", 
    "Flow ID", 
    " Source IP", 
    " Source Port", 
    " Destination IP", 
    " Destination Port", 
    " Timestamp", 
    "SimillarHTTP",
    " Inbound",              # <- Nowy dodatek (zapobieganie oszukiwaniu)
    " Fwd Header Length.1"   # <- Nowy dodatek (usunięcie zbugowanego duplikatu)
]

# 1. Wczytanie CAŁYCH danych
full_df = pd.read_csv(FILE_PATH, low_memory=False)

# Rozdzielenie cech (X) od kolumny docelowej
X_raw = full_df.drop(columns=cols_to_drop + [" Label"], errors="ignore")
y_raw = full_df[" Label"]

# 3. TRANSFORMACJA ETYKIET (Tekst -> 0/1)
# Jeśli to łagodny ruch (BENIGN), dajemy 0. Każdy inny string (atak) dostaje 1.
y_binary = np.where(y_raw.str.upper().str.contains("BENIGN"), 0, 1)

# 4. PODZIAŁ NA TRAIN I TEST (80% trening, 20% test)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, 
    y_binary, 
    test_size=0.2, 
    stratify=y_binary, # KLUCZOWE: Utrzymuje te same proporcje ataków w obu zbiorach!
    random_state=18
)

# 5. Preprocesing (One-Hot Encoding dla cech tekstowych + naprawa inf/NaN + Standaryzacja dla MLP)
X_train_encoded = pd.get_dummies(X_train_raw)
X_test_encoded = pd.get_dummies(X_test_raw).reindex(columns=X_train_encoded.columns, fill_value=0)

X_train = X_train_encoded.astype('float32')
X_test = X_test_encoded.astype('float32')

# --- NAPRAWA BŁĘDÓW ZBIORU CIC-DDoS2019 (Dzielenie przez zero) ---
X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

X_train_clean = X_train.fillna(0)
X_test_clean = X_test.fillna(0)

scaler = StandardScaler()
X_train_mlp = pd.DataFrame(
    scaler.fit_transform(X_train_clean),
    columns=X_train.columns,
    index=X_train.index
)
X_test_mlp = pd.DataFrame(
    scaler.transform(X_test_clean),
    columns=X_test.columns,
    index=X_test.index
)

# 6a. Trening bazowego modelu - XGBoost
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train, y_train)

# 6b. Trening bazowego modelu - Random Forest
rf_model = RandomForestClassifier(n_estimators=50, random_state=18, class_weight='balanced', n_jobs=-1)
rf_model.fit(X_train_clean, y_train)

# 6c. Trening bazowego modelu - MLP (Sieć neuronowa)
mlp_model = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True)
mlp_model.fit(X_train_mlp, y_train)

# 6d. Weryfikacja modeli - Macierze pomyłek (XGBoost, Random Forest, MLP)
models_eval = [
    ("XGBoost", xgb_model, X_test, "confusion_matrix_11_xgb_cic.png"),
    ("Random Forest", rf_model, X_test_clean, "confusion_matrix_11_rf_cic.png"),
    ("MLP", mlp_model, X_test_mlp, "confusion_matrix_11_mlp_cic.png"),
]

fig_all, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_eval, cm_file) in zip(axes, models_eval):
    y_pred = m_obj.predict(X_eval)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"\n=== MACIERZ POMYŁEK (11 Baseline CIC-DDoS2019 - {m_name}) ===")
    print(cm)
    print(f"TN (BENIGN -> BENIGN): {tn} | FP (BENIGN -> Attack): {fp}")
    print(f"FN (Attack -> BENIGN): {fn} | TP (Attack -> Attack): {tp}")
    print("\nRaport klasyfikacji:")
    print(classification_report(y_test, y_pred, target_names=["BENIGN (0)", "Attack (1)"], digits=6))

    fig_single, ax_single = plt.subplots(figsize=(6, 5))
    disp_single = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["BENIGN (0)", "Attack (1)"])
    disp_single.plot(cmap="Blues", ax=ax_single, values_format="d")
    ax_single.set_title(f"Macierz pomyłek - {m_name} (CIC-DDoS2019)")
    fig_single.tight_layout()
    fig_single.savefig(cm_file, bbox_inches='tight', dpi=300)
    plt.close(fig_single)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["BENIGN (0)", "Attack (1)"])
    disp.plot(cmap="Blues", ax=ax, values_format="d", colorbar=False)
    ax.set_title(f"{m_name} (CIC-DDoS2019)")

fig_all.tight_layout()
fig_all.savefig("confusion_matrix_11_baseline_cic.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_all)

# Przygotowanie próbek do globalnego SHAP
X_sample_xgb = X_test.iloc[:TREE_SHAP_SAMPLES]
X_sample_rf = X_test_clean.iloc[:TREE_SHAP_SAMPLES]
X_sample_mlp_opt = X_test_mlp.iloc[:MLP_SHAP_SAMPLES]

# 7a. Generowanie globalnego SHAP - XGBoost (TreeExplainer, N=1000)
print(f"\nGenerowanie globalnego SHAP dla XGBoost (TreeExplainer, N={TREE_SHAP_SAMPLES})...")
t0_xgb = time.perf_counter()
explainer_xgb = shap.TreeExplainer(xgb_model.get_booster())
shap_values_xgb = explainer_xgb.shap_values(X_sample_xgb)
t_xgb_shap = time.perf_counter() - t0_xgb

plt.close('all')
shap.summary_plot(shap_values_xgb, X_sample_xgb, show=False)
plt.title("Globalny SHAP - XGBoost (CIC-DDoS2019)", pad=15)
plt.tight_layout()
plt.savefig("shap_global.png", bbox_inches='tight', dpi=300)
plt.savefig("shap_global_11_xgb.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

# 7b. Generowanie globalnego SHAP - Random Forest (TreeExplainer, N=1000)
print(f"Generowanie globalnego SHAP dla Random Forest (TreeExplainer, N={TREE_SHAP_SAMPLES})...")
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

plt.close('all')
shap.summary_plot(shap_values_rf, X_sample_rf, show=False)
plt.title("Globalny SHAP - Random Forest (CIC-DDoS2019)", pad=15)
plt.tight_layout()
plt.savefig("shap_global_11_rf.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

# 7c. Generowanie globalnego SHAP - MLP (KernelExplainer, próbka zoptymalizowana N=100)
print(f"Generowanie globalnego SHAP dla MLP (KernelExplainer, N={MLP_SHAP_SAMPLES})...")
t0_mlp = time.perf_counter()
bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)), random_state=18), 20)
explainer_mlp = shap.KernelExplainer(lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns))[:, 1], bg_mlp)
shap_values_mlp = explainer_mlp.shap_values(X_sample_mlp_opt, nsamples=100, silent=True)
t_mlp_shap = time.perf_counter() - t0_mlp

plt.close('all')
shap.summary_plot(shap_values_mlp, X_sample_mlp_opt, show=False)
plt.title(f"Globalny SHAP - MLP (CIC-DDoS2019, N={MLP_SHAP_SAMPLES})", pad=15)
plt.tight_layout()
plt.savefig("shap_global_11_mlp.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

# 7d. Analiza wydajności SHAP (Uzasadnienie mniejszej próbki dla MLP w pracy inżynierskiej)
xgb_ms_per_sample = (t_xgb_shap / TREE_SHAP_SAMPLES) * 1000
rf_ms_per_sample = (t_rf_shap / TREE_SHAP_SAMPLES) * 1000
mlp_ms_per_sample = (t_mlp_shap / MLP_SHAP_SAMPLES) * 1000
est_mlp_1000_s = (mlp_ms_per_sample * TREE_SHAP_SAMPLES) / 1000

print("\n=== PORÓWNANIE WYDAJNOŚCI GLOBALNEGO SHAP (CIC-DDoS2019 - UZASADNIENIE DOBORU PRÓBKI) ===")
print(f"1. XGBoost (TreeExplainer)       : {t_xgb_shap:7.2f} s dla N={TREE_SHAP_SAMPLES} ({xgb_ms_per_sample:6.2f} ms/próbkę)")
print(f"2. Random Forest (TreeExplainer) : {t_rf_shap:7.2f} s dla N={TREE_SHAP_SAMPLES} ({rf_ms_per_sample:6.2f} ms/próbkę)")
print(f"3. MLP (KernelExplainer, N={MLP_SHAP_SAMPLES:<3}) : {t_mlp_shap:7.2f} s dla N={MLP_SHAP_SAMPLES}  ({mlp_ms_per_sample:6.2f} ms/próbkę)")
print(f"   -> [UWAGA WYDAJNOŚCIOWA] Narzut KernelExplainer względem XGB TreeExplainer: {mlp_ms_per_sample / max(xgb_ms_per_sample, 1e-6):.1f}x wolniej na próbkę!")
print(f"   -> Estymowany czas MLP (KernelExplainer) dla pełnego N={TREE_SHAP_SAMPLES}: ~{est_mlp_1000_s:.1f} s (~{est_mlp_1000_s/60:.1f} min).")

if RUN_FULL_1000_MLP_SHAP:
    print(f"\n[TRYB PEŁNY N=1000] Uruchamianie nieoptymalnego KernelExplainer dla MLP na N={TREE_SHAP_SAMPLES} próbkach...")
    X_sample_mlp_full = X_test_mlp.iloc[:TREE_SHAP_SAMPLES]
    t0_mlp_full = time.perf_counter()
    shap_values_mlp_full = explainer_mlp.shap_values(X_sample_mlp_full, nsamples=100, silent=True)
    t_mlp_full = time.perf_counter() - t0_mlp_full
    print(f"[WYNIK N=1000] Czas MLP KernelExplainer (N={TREE_SHAP_SAMPLES}): {t_mlp_full:.2f} s (degradacja czasu wykonania!)")
    plt.close('all')
    shap.summary_plot(shap_values_mlp_full, X_sample_mlp_full, show=False)
    plt.title(f"Globalny SHAP - MLP (CIC-DDoS2019, N={TREE_SHAP_SAMPLES})", pad=15)
    plt.tight_layout()
    plt.savefig("shap_global_11_mlp_1000.png", bbox_inches='tight', dpi=300)
    plt.show()
    plt.close('all')

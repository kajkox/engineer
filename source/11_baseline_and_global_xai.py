import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import shap
import matplotlib.pyplot as plt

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

# 5. Preprocesing (One-Hot Encoding dla cech tekstowych)
# Musimy połączyć zbiory na chwilę do OHE, żeby uniknąć różnic w kolumnach
X_train_encoded = pd.get_dummies(X_train_raw)
X_test_encoded = pd.get_dummies(X_test_raw).reindex(columns=X_train_encoded.columns, fill_value=0)

# Rzutowanie dla C++
X_train = X_train_encoded.astype('float32')
X_test = X_test_encoded.astype('float32')

# --- NAPRAWA BŁĘDÓW ZBIORU CIC-DDoS2019 (Dzielenie przez zero) ---
# Zamiana nieskończoności na NaN, z którymi XGBoost radzi sobie natywnie
X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
X_test.replace([np.inf, -np.inf], np.nan, inplace=True)

# 6. Trening bazowego modelu z balansem klas
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
model.fit(X_train, y_train)

# 6b. Weryfikacja modelu - Macierz pomyłek
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print("\n=== MACIERZ POMYŁEK (11 - XGBoost Baseline CIC-DDoS2019) ===")
print(cm)
print(f"TN (BENIGN -> BENIGN): {tn} | FP (BENIGN -> Attack): {fp}")
print(f"FN (Attack -> BENIGN): {fn} | TP (Attack -> Attack): {tp}")
print("\nRaport klasyfikacji:")
print(classification_report(y_test, y_pred, target_names=["BENIGN (0)", "Attack (1)"], digits=6))

fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["BENIGN (0)", "Attack (1)"])
disp.plot(cmap="Blues", ax=ax_cm, values_format="d")
plt.title("Macierz pomyłek - XGBoost Baseline (CIC-DDoS2019)")
plt.tight_layout()
plt.savefig("confusion_matrix_11_baseline_cic.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_cm)

# 7. Generowanie SHAP (Odkrycie artefaktu sttl)
print("Generowanie globalnego SHAP...")
booster = model.get_booster()
explainer = shap.TreeExplainer(booster)
X_sample = X_test.iloc[:1000]

shap_values = explainer.shap_values(X_sample)
shap.summary_plot(shap_values, X_sample, show=False)
plt.tight_layout()
plt.savefig("shap_global.png", bbox_inches='tight', dpi=300)
plt.show()
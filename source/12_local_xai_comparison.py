import pandas as pd
import xgboost as xgb
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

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

# 2. Trening czystego modelu
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
model.fit(X_train, y_train)

# 3. Wyjaśnienia Lokalne dla pakietu (np. indeks 5)
instance_idx = 13
instance = X_test.iloc[instance_idx]
print(f"Ewaluacja pakietu nr {instance_idx} (Prawdziwa etykieta: {y_test[instance_idx]})")

# --- SHAP ---
explainer_shap = shap.TreeExplainer(model.get_booster())
shap_vals_local = explainer_shap(X_test.iloc[instance_idx:instance_idx+1])
shap.waterfall_plot(shap_vals_local[0], show=False)
plt.title(f"SHAP Waterfall (Próbka {instance_idx})", pad=20)
plt.tight_layout()
plt.savefig(f"shap_waterfall_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()

# --- LIME ---
explainer_lime = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=X_train.columns.tolist(),
    class_names=['Normal', 'Attack'],
    mode='classification',
    random_state=18,
    discretize_continuous=False
)
lime_exp = explainer_lime.explain_instance(instance.values, model.predict_proba, num_features=10)
fig_lime = lime_exp.as_pyplot_figure()
plt.title(f"LIME Explanation (Próbka {instance_idx})", pad=20)
plt.tight_layout()
fig_lime.savefig(f"lime_explanation_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()
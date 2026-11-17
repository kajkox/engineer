import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier # --- DODANO: MLP ---
from sklearn.preprocessing import StandardScaler # --- DODANO: MLP ---
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from scipy import stats

# 1. Ładowanie i preprocesing danych CIC-DDoS2019 pod K-Fold
full_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\sampled_dataset.csv", low_memory=False)

cols_to_drop = [
    "Unnamed: 0", "Flow ID", " Source IP", " Source Port", 
    " Destination IP", " Destination Port", " Timestamp", "SimillarHTTP",
    " Inbound", " Fwd Header Length.1"
]

# Ekstrakcja i binarizacja etykiet (Tekst -> 0/1). 
y_raw = full_df[" Label"]
y_full = pd.Series(np.where(y_raw.str.upper().str.contains("BENIGN"), 0, 1))

# Oddzielenie cech i usunięcie zanieczyszczeń oraz samej etykiety
X_raw = full_df.drop(columns=cols_to_drop + [" Label"], errors="ignore")

# One-Hot Encoding dla zmiennych kategorycznych
X_full = pd.get_dummies(X_raw).astype('float32')

# KRYTYCZNE DLA CIC-DDoS2019: Zamiana dzielenia przez zero (inf) na brak danych (NaN)
X_full.replace([np.inf, -np.inf], np.nan, inplace=True)

# 2. Inicjalizacja K-Fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=18)
xgb_f1_scores, rf_f1_scores, mlp_f1_scores = [], [], [] # --- ZMODYFIKOWANO: MLP ---

print("Rozpoczęcie 5-Fold Cross Validation dla CIC-DDoS2019 (~500k rekordów)...")
for fold, (train_idx, test_idx) in enumerate(skf.split(X_full, y_full), 1):
    X_tr, X_te = X_full.iloc[train_idx], X_full.iloc[test_idx]
    y_tr, y_te = y_full.iloc[train_idx], y_full.iloc[test_idx]
    
    # XGBoost
    scale_w = (y_tr == 0).sum() / (y_tr == 1).sum()
    xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_w)
    xgb_model.fit(X_tr, y_tr)
    xgb_rep = classification_report(y_te, xgb_model.predict(X_te), output_dict=True)
    xgb_f1_scores.append(xgb_rep['1']['f1-score'])
    
    # Random Forest
    rf_model = RandomForestClassifier(n_estimators=50, random_state=18, class_weight='balanced', n_jobs=-1)
    rf_model.fit(X_tr, y_tr)
    rf_rep = classification_report(y_te, rf_model.predict(X_te), output_dict=True)
    rf_f1_scores.append(rf_rep['1']['f1-score'])

    # --- DODANO: MLP ---
    # MLP dla tego zbioru dostało NaN z powodu infów, więc .fillna(0) jest tu kluczowe
    scaler = StandardScaler()
    X_tr_mlp = scaler.fit_transform(X_tr.fillna(0))
    X_te_mlp = scaler.transform(X_te.fillna(0))
    
    mlp_model = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True)
    mlp_model.fit(X_tr_mlp, y_tr)
    mlp_rep = classification_report(y_te, mlp_model.predict(X_te_mlp), output_dict=True)
    mlp_f1_scores.append(mlp_rep['1']['f1-score'])
    # -------------------
    
    # --- ZMODYFIKOWANO PRINT: MLP ---
    print(f"Fold {fold} - XGB: {xgb_f1_scores[-1]:.10f} | RF: {rf_f1_scores[-1]:.10f} | MLP: {mlp_f1_scores[-1]:.10f}")

# 3. Podsumowanie i Analiza Statystyczna
print("\n=== WYNIKI ===")
print(f"XGBoost F1: {np.mean(xgb_f1_scores):.10f} +/- {np.std(xgb_f1_scores):.10f}")
print(f"RF F1:      {np.mean(rf_f1_scores):.10f} +/- {np.std(rf_f1_scores):.10f}")
print(f"MLP F1:     {np.mean(mlp_f1_scores):.10f} +/- {np.std(mlp_f1_scores):.10f}") # --- DODANO: MLP ---

# Test T-Studenta dla prób zależnych
t_stat, p_val = stats.ttest_rel(rf_f1_scores, xgb_f1_scores)
print("\n=== WERYFIKACJA STATYSTYCZNA (Paired T-Test: RF vs XGB) ===")
print(f"Wartość p-value: {p_val:.5f}")
if p_val < 0.05:
    print("Wniosek do pracy: Różnica między Random Forest a XGBoost jest STATYSTCZNIE ISTOTNA.")
else:
    print("Wniosek do pracy: Brak podstaw do odrzucenia hipotezy zerowej. Modele są statystycznie równorzędne.")

print("\nRozkład etykiet:")
print(full_df[' Label'].value_counts())
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parent.parent
FILE_PATH = ROOT_DIR / "datasets" / "sampled_dataset.csv"
FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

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

# 1. Wczytanie i przygotowanie danych CIC-DDoS2019
full_df = pd.read_csv(FILE_PATH, low_memory=False)
y_raw = full_df[" Label"]
y_full = pd.Series(np.where(y_raw.str.upper().str.contains("BENIGN"), 0, 1))

X_raw = full_df.drop(columns=cols_to_drop + [" Label"], errors="ignore")
X_full = pd.get_dummies(X_raw).astype("float32")
X_full.replace([np.inf, -np.inf], np.nan, inplace=True)

# 2. Walidacja krzyżowa 5-Fold Stratified K-Fold
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=18)
xgb_f1_scores, rf_f1_scores, mlp_f1_scores = [], [], []
xgb_cm_total = np.zeros((2, 2), dtype=np.int64)
rf_cm_total = np.zeros((2, 2), dtype=np.int64)
mlp_cm_total = np.zeros((2, 2), dtype=np.int64)

print(f"Uruchamianie 5-krotnej walidacji krzyżowej (CIC-DDoS2019, {len(full_df)} rekordów)...")
for fold, (train_idx, test_idx) in enumerate(skf.split(X_full, y_full), 1):
    X_tr, X_te = X_full.iloc[train_idx], X_full.iloc[test_idx]
    y_tr, y_te = y_full.iloc[train_idx], y_full.iloc[test_idx]

    # 2a. Trening i predykcja - XGBoost
    scale_w = (y_tr == 0).sum() / (y_tr == 1).sum()
    xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_w)
    xgb_model.fit(X_tr, y_tr)
    xgb_pred = xgb_model.predict(X_te)
    xgb_rep = classification_report(y_te, xgb_pred, output_dict=True)
    xgb_f1_scores.append(xgb_rep["1"]["f1-score"])
    xgb_cm = confusion_matrix(y_te, xgb_pred, labels=[0, 1])
    xgb_cm_total += xgb_cm

    # 2b. Trening i predykcja - Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=50, random_state=18, class_weight="balanced", n_jobs=-1
    )
    rf_model.fit(X_tr, y_tr)
    rf_pred = rf_model.predict(X_te)
    rf_rep = classification_report(y_te, rf_pred, output_dict=True)
    rf_f1_scores.append(rf_rep["1"]["f1-score"])
    rf_cm = confusion_matrix(y_te, rf_pred, labels=[0, 1])
    rf_cm_total += rf_cm

    # 2c. Trening i predykcja - MLP
    scaler = StandardScaler()
    X_tr_mlp = scaler.fit_transform(X_tr.fillna(0))
    X_te_mlp = scaler.transform(X_te.fillna(0))

    mlp_model = MLPClassifier(
        hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True
    )
    mlp_model.fit(X_tr_mlp, y_tr)
    mlp_pred = mlp_model.predict(X_te_mlp)
    mlp_rep = classification_report(y_te, mlp_pred, output_dict=True)
    mlp_f1_scores.append(mlp_rep["1"]["f1-score"])
    mlp_cm = confusion_matrix(y_te, mlp_pred, labels=[0, 1])
    mlp_cm_total += mlp_cm

    print(
        f"Fold {fold} | F1(Attack) -> XGB: {xgb_f1_scores[-1]:.6f} | "
        f"RF: {rf_f1_scores[-1]:.6f} | MLP: {mlp_f1_scores[-1]:.6f}"
    )

# 3. Podsumowanie wyników i sumaryczne macierze pomyłek
print("\nŚrednie F1 (5-Fold CIC-DDoS2019):")
print(f"  XGBoost       : {np.mean(xgb_f1_scores):.6f} +/- {np.std(xgb_f1_scores):.6f}")
print(f"  Random Forest : {np.mean(rf_f1_scores):.6f} +/- {np.std(rf_f1_scores):.6f}")
print(f"  MLP           : {np.mean(mlp_f1_scores):.6f} +/- {np.std(mlp_f1_scores):.6f}")

summary_cms = [
    ("XGBoost", xgb_cm_total),
    ("Random Forest", rf_cm_total),
    ("MLP", mlp_cm_total),
]
class_labels = ["BENIGN (0)", "Attack (1)"]

print("\nSumaryczne macierze pomyłek (out-of-fold):")
for model_name, cm_tot in summary_cms:
    tn, fp, fn, tp = cm_tot.ravel()
    print(f"  {model_name:<14} -> TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")

fig_cm, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (model_name, cm_tot) in zip(axes, summary_cms):
    ConfusionMatrixDisplay(confusion_matrix=cm_tot, display_labels=class_labels).plot(
        cmap="Blues", ax=ax, values_format="d", colorbar=False
    )
    ax.set_title(f"{model_name} (5-Fold CIC-DDoS2019)")

plt.tight_layout()
plt.savefig(FIGURES_DIR / "confusion_matrix_13_kfold_cic.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_cm)

# 4. Test t-Studenta dla prób zależnych (RF vs XGBoost) i rozkład etykiet
t_stat, p_val = stats.ttest_rel(rf_f1_scores, xgb_f1_scores)
print(f"\nTest t-Studenta (RF vs XGBoost): t = {t_stat:.4f}, p-value = {p_val:.5f}")
if p_val < 0.05:
    print("Różnica skuteczności między Random Forest a XGBoost jest istotna statystycznie (alfa = 0.05).")
else:
    print("Brak istotnej statystycznie różnicy między modelami (alfa = 0.05).")

print("\nRozkład klas w badanym zbiorze:")
print(full_df[" Label"].value_counts())

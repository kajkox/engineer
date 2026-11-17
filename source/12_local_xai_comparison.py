import pandas as pd
import xgboost as xgb
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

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

# 5. Preprocesing (One-Hot Encoding + naprawa inf/NaN + Standaryzacja dla MLP)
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

# 6a. Trening czystego modelu - XGBoost
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train, y_train)

# 6b. Trening czystego modelu - Random Forest
rf_model = RandomForestClassifier(n_estimators=50, random_state=18, class_weight='balanced', n_jobs=-1)
rf_model.fit(X_train_clean, y_train)

# 6c. Trening czystego modelu - MLP (Sieć neuronowa)
mlp_model = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True)
mlp_model.fit(X_train_mlp, y_train)

# 6d. Weryfikacja modeli - Macierze pomyłek (XGBoost, Random Forest, MLP)
models_eval = [
    ("XGBoost", xgb_model, X_test, "confusion_matrix_12_xgb_cic.png"),
    ("Random Forest", rf_model, X_test_clean, "confusion_matrix_12_rf_cic.png"),
    ("MLP", mlp_model, X_test_mlp, "confusion_matrix_12_mlp_cic.png"),
]

preds_dict = {}
fig_all, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_eval, cm_file) in zip(axes, models_eval):
    y_pred = m_obj.predict(X_eval)
    preds_dict[m_name] = y_pred
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"\n=== MACIERZ POMYŁEK (12 CIC-DDoS2019 - {m_name}) ===")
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
fig_all.savefig("confusion_matrix_12_local_cic.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_all)

# 7. Wybór pakietu do lokalnego porównania SHAP vs LIME
instance_idx = 13
instance_xgb = X_test.iloc[instance_idx]
instance_rf = X_test_clean.iloc[instance_idx]
instance_mlp = X_test_mlp.iloc[instance_idx]
true_label = y_test[instance_idx]

print(f"\n=== EWALUACJA LOKALNA PAKIETU NR {instance_idx} (Prawdziwa etykieta: {true_label}) ===")
print(f"  XGBoost       -> predykcja: {preds_dict['XGBoost'][instance_idx]} (P(Attack) = {xgb_model.predict_proba(X_test.iloc[instance_idx:instance_idx+1])[0, 1]:.6f})")
print(f"  Random Forest -> predykcja: {preds_dict['Random Forest'][instance_idx]} (P(Attack) = {rf_model.predict_proba(X_test_clean.iloc[instance_idx:instance_idx+1])[0, 1]:.6f})")
print(f"  MLP           -> predykcja: {preds_dict['MLP'][instance_idx]} (P(Attack) = {mlp_model.predict_proba(X_test_mlp.iloc[instance_idx:instance_idx+1])[0, 1]:.6f})")

# Inicjalizacja LIME (podpróbka treningowa dla szybkości i stabilności przy ~400k wierszach CIC)
lime_train_sample = X_train_clean.sample(n=min(20000, len(X_train_clean)), random_state=18)
lime_train_mlp_sample = X_train_mlp.sample(n=min(20000, len(X_train_mlp)), random_state=18)

explainer_lime_tree = lime.lime_tabular.LimeTabularExplainer(
    training_data=lime_train_sample.values,
    feature_names=X_train.columns.tolist(),
    class_names=['Normal', 'Attack'],
    mode='classification',
    random_state=18,
    discretize_continuous=False
)
explainer_lime_mlp = lime.lime_tabular.LimeTabularExplainer(
    training_data=lime_train_mlp_sample.values,
    feature_names=X_train.columns.tolist(),
    class_names=['Normal', 'Attack'],
    mode='classification',
    random_state=18,
    discretize_continuous=False
)

# 8a. Lokalne XAI (SHAP + LIME) - XGBoost
print("\nGenerowanie lokalnego SHAP i LIME dla XGBoost...")
explainer_shap_xgb = shap.TreeExplainer(xgb_model.get_booster())
shap_vals_xgb = explainer_shap_xgb(X_test.iloc[instance_idx:instance_idx+1])
plt.close('all')
shap.waterfall_plot(shap_vals_xgb[0], show=False)
plt.title(f"SHAP Waterfall - XGBoost (Próbka {instance_idx})", pad=20)
plt.tight_layout()
plt.savefig(f"shap_waterfall_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.savefig(f"shap_waterfall_12_xgb_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

lime_exp_xgb = explainer_lime_tree.explain_instance(instance_xgb.values, xgb_model.predict_proba, num_features=10)
fig_lime_xgb = lime_exp_xgb.as_pyplot_figure()
plt.title(f"LIME Explanation - XGBoost (Próbka {instance_idx})", pad=20)
plt.tight_layout()
fig_lime_xgb.savefig(f"lime_explanation_{instance_idx}.png", bbox_inches='tight', dpi=300)
fig_lime_xgb.savefig(f"lime_explanation_12_xgb_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_lime_xgb)

# 8b. Lokalne XAI (SHAP + LIME) - Random Forest
print("Generowanie lokalnego SHAP i LIME dla Random Forest...")
explainer_shap_rf = shap.TreeExplainer(rf_model)
shap_vals_rf = explainer_shap_rf(X_test_clean.iloc[instance_idx:instance_idx+1], check_additivity=False)
shap_rf_single = shap_vals_rf[0, :, 1] if len(shap_vals_rf.shape) == 3 else shap_vals_rf[0]
plt.close('all')
shap.waterfall_plot(shap_rf_single, show=False)
plt.title(f"SHAP Waterfall - Random Forest (Próbka {instance_idx})", pad=20)
plt.tight_layout()
plt.savefig(f"shap_waterfall_12_rf_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

lime_exp_rf = explainer_lime_tree.explain_instance(
    instance_rf.values,
    lambda x: rf_model.predict_proba(pd.DataFrame(x, columns=X_train.columns)),
    num_features=10
)
fig_lime_rf = lime_exp_rf.as_pyplot_figure()
plt.title(f"LIME Explanation - Random Forest (Próbka {instance_idx})", pad=20)
plt.tight_layout()
fig_lime_rf.savefig(f"lime_explanation_12_rf_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_lime_rf)

# 8c. Lokalne XAI (SHAP + LIME) - MLP
print("Generowanie lokalnego SHAP i LIME dla MLP...")
bg_mlp = shap.kmeans(lime_train_mlp_sample.sample(n=min(5000, len(lime_train_mlp_sample)), random_state=18), 20)
explainer_shap_mlp = shap.KernelExplainer(
    lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns))[:, 1],
    bg_mlp
)
sv_mlp_local = explainer_shap_mlp.shap_values(X_test_mlp.iloc[instance_idx:instance_idx+1], nsamples=500, silent=True)
shap_exp_mlp = shap.Explanation(
    values=sv_mlp_local[0],
    base_values=float(np.asarray(explainer_shap_mlp.expected_value).ravel()[0]),
    data=instance_mlp.values,
    feature_names=X_train.columns.tolist()
)
plt.close('all')
shap.waterfall_plot(shap_exp_mlp, show=False)
plt.title(f"SHAP Waterfall - MLP (Próbka {instance_idx})", pad=20)
plt.tight_layout()
plt.savefig(f"shap_waterfall_12_mlp_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close('all')

lime_exp_mlp = explainer_lime_mlp.explain_instance(
    instance_mlp.values,
    lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns)),
    num_features=10
)
fig_lime_mlp = lime_exp_mlp.as_pyplot_figure()
plt.title(f"LIME Explanation - MLP (Próbka {instance_idx})", pad=20)
plt.tight_layout()
fig_lime_mlp.savefig(f"lime_explanation_12_mlp_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_lime_mlp)

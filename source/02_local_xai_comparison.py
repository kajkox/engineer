import pandas as pd
import xgboost as xgb
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

# 1. Wczytanie danych z USUNIĘCIEM 'sttl'
train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\UNSW_NB15_training-set.csv")
test_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\UNSW_NB15_testing-set.csv")

# cols_to_drop = ["label", "attack_cat", "id", "sttl"]
cols_to_drop = ["label", "attack_cat", "id", "sttl", "dttl", "ct_state_ttl"]
X_train = pd.get_dummies(train_df.drop(columns=cols_to_drop, errors="ignore")).astype('float32')
y_train = train_df["label"]
X_test = pd.get_dummies(test_df.drop(columns=cols_to_drop, errors="ignore")).reindex(columns=X_train.columns, fill_value=0).astype('float32')
y_test = test_df["label"]

# 2. Trening czystego modelu
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
model.fit(X_train, y_train)

# 2b. Weryfikacja czystego modelu - Macierz pomyłek
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
tn, fp, fn, tp = cm.ravel()

print("\n=== MACIERZ POMYŁEK (02 - XGBoost bez cech TTL, UNSW-NB15) ===")
print(cm)
print(f"TN (Normal -> Normal): {tn} | FP (Normal -> Attack): {fp}")
print(f"FN (Attack -> Normal): {fn} | TP (Attack -> Attack): {tp}")
print("\nRaport klasyfikacji:")
print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Attack (1)"], digits=4))

fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Attack (1)"])
disp.plot(cmap="Blues", ax=ax_cm, values_format="d")
plt.title("Macierz pomyłek - XGBoost bez TTL (UNSW-NB15)")
plt.tight_layout()
plt.savefig("confusion_matrix_02_clean_unsw.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_cm)

# 3. Wyjaśnienia Lokalne dla pakietu (np. indeks 5)
instance_idx = 65834
instance = X_test.iloc[instance_idx]
print(f"Ewaluacja pakietu nr {instance_idx} (Prawdziwa etykieta: {y_test.iloc[instance_idx]}, Predykcja modelu: {y_pred[instance_idx]})")

# --- SHAP ---
explainer_shap = shap.TreeExplainer(model.get_booster())
shap_vals_local = explainer_shap(X_test.iloc[instance_idx:instance_idx+1])
shap.waterfall_plot(shap_vals_local[0], show=False)
plt.title(f"SHAP Waterfall (Próbka {instance_idx})", pad=20)
plt.tight_layout()
plt.savefig(f"shap_waterfall_sample_{instance_idx}.png", bbox_inches='tight', dpi=300)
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
plt.tight_layout()
fig_lime.savefig(f"lime_explanation_{instance_idx}.png", bbox_inches='tight', dpi=300)
plt.show()
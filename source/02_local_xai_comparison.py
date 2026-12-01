from pathlib import Path

import lime.lime_tabular
import matplotlib.pyplot as plt
import numpy as np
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

# 1. Wczytanie danych UNSW-NB15 po usunięciu cech z rodziny TTL
train_df = pd.read_csv(DATA_DIR / "UNSW_NB15_training-set.csv")
test_df = pd.read_csv(DATA_DIR / "UNSW_NB15_testing-set.csv")

cols_to_drop = ["label", "attack_cat", "id", "sttl", "dttl", "ct_state_ttl"]
X_train = pd.get_dummies(train_df.drop(columns=cols_to_drop, errors="ignore")).astype("float32")
y_train = train_df["label"]
X_test = (
    pd.get_dummies(test_df.drop(columns=cols_to_drop, errors="ignore"))
    .reindex(columns=X_train.columns, fill_value=0)
    .astype("float32")
)
y_test = test_df["label"]

scaler = StandardScaler()
X_train_mlp = pd.DataFrame(
    scaler.fit_transform(X_train.fillna(0)),
    columns=X_train.columns,
    index=X_train.index,
)
X_test_mlp = pd.DataFrame(
    scaler.transform(X_test.fillna(0)),
    columns=X_test.columns,
    index=X_test.index,
)

# 2a. Trening modelu - XGBoost
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train, y_train)

# 2b. Trening modelu - Random Forest
rf_model = RandomForestClassifier(
    n_estimators=50, random_state=18, class_weight="balanced", n_jobs=-1
)
rf_model.fit(X_train, y_train)

# 2c. Trening modelu - MLP
mlp_model = MLPClassifier(
    hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True
)
mlp_model.fit(X_train_mlp, y_train)

# 3. Ewaluacja modeli i zapis macierzy pomyłek
models_eval = [
    ("XGBoost", xgb_model, X_test, "confusion_matrix_02_xgb_unsw.png"),
    ("Random Forest", rf_model, X_test, "confusion_matrix_02_rf_unsw.png"),
    ("MLP", mlp_model, X_test_mlp, "confusion_matrix_02_mlp_unsw.png"),
]
class_labels = ["Normal (0)", "Attack (1)"]
preds_dict = {}

fig_all, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_eval, cm_file) in zip(axes, models_eval):
    y_pred = m_obj.predict(X_eval)
    preds_dict[m_name] = y_pred
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print(f"\n--- {m_name} (UNSW-NB15 bez TTL) ---")
    print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")
    print(classification_report(y_test, y_pred, target_names=class_labels, digits=4))

    fig_single, ax_single = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels).plot(
        cmap="Blues", ax=ax_single, values_format="d"
    )
    ax_single.set_title(f"Macierz pomyłek - {m_name} bez TTL (UNSW-NB15)")
    fig_single.tight_layout()
    fig_single.savefig(FIGURES_DIR / cm_file, bbox_inches="tight", dpi=300)
    plt.close(fig_single)

    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels).plot(
        cmap="Blues", ax=ax, values_format="d", colorbar=False
    )
    ax.set_title(f"{m_name} (bez TTL, UNSW-NB15)")

fig_all.tight_layout()
fig_all.savefig(FIGURES_DIR / "confusion_matrix_02_clean_unsw.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_all)

# 4. Przygotowanie próbki testowej i inicjalizacja LIME
instance_idx = 65834
instance_tree = X_test.iloc[instance_idx]
instance_mlp = X_test_mlp.iloc[instance_idx]
true_label = y_test.iloc[instance_idx]
feature_cols = X_train.columns

p_xgb = xgb_model.predict_proba(X_test.iloc[instance_idx : instance_idx + 1])[0, 1]
p_rf = rf_model.predict_proba(X_test.iloc[instance_idx : instance_idx + 1])[0, 1]
p_mlp = mlp_model.predict_proba(X_test_mlp.iloc[instance_idx : instance_idx + 1])[0, 1]

print(f"\nPredykcje lokalne dla obserwacji nr {instance_idx} (etykieta rzeczywista: {true_label}):")
print(f"  XGBoost       : klasa {preds_dict['XGBoost'][instance_idx]} (P(Attack) = {p_xgb:.4f})")
print(f"  Random Forest : klasa {preds_dict['Random Forest'][instance_idx]} (P(Attack) = {p_rf:.4f})")
print(f"  MLP           : klasa {preds_dict['MLP'][instance_idx]} (P(Attack) = {p_mlp:.4f})")

explainer_lime_tree = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=feature_cols.tolist(),
    class_names=["Normal", "Attack"],
    mode="classification",
    random_state=18,
    discretize_continuous=False,
)
explainer_lime_mlp = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_mlp.values,
    feature_names=feature_cols.tolist(),
    class_names=["Normal", "Attack"],
    mode="classification",
    random_state=18,
    discretize_continuous=False,
)

# 5a. Lokalne wyjaśnienia SHAP i LIME - XGBoost
print("\nGenerowanie lokalnych wyjaśnień dla XGBoost...")
explainer_shap_xgb = shap.TreeExplainer(xgb_model.get_booster())
shap_vals_xgb = explainer_shap_xgb(X_test.iloc[instance_idx : instance_idx + 1])
plt.close("all")
shap.waterfall_plot(shap_vals_xgb[0], show=False)
plt.title(f"SHAP Waterfall - XGBoost (Próbka {instance_idx})", pad=20)
plt.tight_layout()
plt.savefig(FIGURES_DIR / f"shap_waterfall_sample_{instance_idx}.png", bbox_inches="tight", dpi=300)
plt.savefig(FIGURES_DIR / f"shap_waterfall_02_xgb_sample_{instance_idx}.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

lime_exp_xgb = explainer_lime_tree.explain_instance(
    instance_tree.values, xgb_model.predict_proba, num_features=10
)
fig_lime_xgb = lime_exp_xgb.as_pyplot_figure()
plt.title(f"LIME Explanation - XGBoost (Próbka {instance_idx})", pad=20)
plt.tight_layout()
fig_lime_xgb.savefig(FIGURES_DIR / f"lime_explanation_{instance_idx}.png", bbox_inches="tight", dpi=300)
fig_lime_xgb.savefig(FIGURES_DIR / f"lime_explanation_02_xgb_{instance_idx}.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_lime_xgb)

# 5b. Lokalne wyjaśnienia SHAP i LIME - Random Forest
print("Generowanie lokalnych wyjaśnień dla Random Forest...")
explainer_shap_rf = shap.TreeExplainer(rf_model)
shap_vals_rf = explainer_shap_rf(
    X_test.iloc[instance_idx : instance_idx + 1], check_additivity=False
)
shap_rf_single = shap_vals_rf[0, :, 1] if len(shap_vals_rf.shape) == 3 else shap_vals_rf[0]
plt.close("all")
shap.waterfall_plot(shap_rf_single, show=False)
plt.title(f"SHAP Waterfall - Random Forest (Próbka {instance_idx})", pad=20)
plt.tight_layout()
plt.savefig(FIGURES_DIR / f"shap_waterfall_02_rf_sample_{instance_idx}.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

lime_exp_rf = explainer_lime_tree.explain_instance(
    instance_tree.values,
    lambda x: rf_model.predict_proba(pd.DataFrame(x, columns=feature_cols)),
    num_features=10,
)
fig_lime_rf = lime_exp_rf.as_pyplot_figure()
plt.title(f"LIME Explanation - Random Forest (Próbka {instance_idx})", pad=20)
plt.tight_layout()
fig_lime_rf.savefig(FIGURES_DIR / f"lime_explanation_02_rf_{instance_idx}.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_lime_rf)

# 5c. Lokalne wyjaśnienia SHAP i LIME - MLP
print("Generowanie lokalnych wyjaśnień dla MLP...")
bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)), random_state=18), 20)
explainer_shap_mlp = shap.KernelExplainer(
    lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=feature_cols))[:, 1],
    bg_mlp,
)
sv_mlp_local = explainer_shap_mlp.shap_values(
    X_test_mlp.iloc[instance_idx : instance_idx + 1], nsamples=500, silent=True
)
shap_exp_mlp = shap.Explanation(
    values=sv_mlp_local[0],
    base_values=float(np.asarray(explainer_shap_mlp.expected_value).ravel()[0]),
    data=instance_mlp.values,
    feature_names=feature_cols.tolist(),
)
plt.close("all")
shap.waterfall_plot(shap_exp_mlp, show=False)
plt.title(f"SHAP Waterfall - MLP (Próbka {instance_idx})", pad=20)
plt.tight_layout()
plt.savefig(FIGURES_DIR / f"shap_waterfall_02_mlp_sample_{instance_idx}.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close("all")

lime_exp_mlp = explainer_lime_mlp.explain_instance(
    instance_mlp.values,
    lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=feature_cols)),
    num_features=10,
)
fig_lime_mlp = lime_exp_mlp.as_pyplot_figure()
plt.title(f"LIME Explanation - MLP (Próbka {instance_idx})", pad=20)
plt.tight_layout()
fig_lime_mlp.savefig(FIGURES_DIR / f"lime_explanation_02_mlp_{instance_idx}.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_lime_mlp)

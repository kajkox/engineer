"""Eksperyment skalowalności i wydajności metod XAI (SHAP TreeExplainer vs KernelExplainer vs LIME).

Skrypt stanowi bezpośrednie uzasadnienie metodologiczne do pracy inżynierskiej,
dlaczego dla modelu sieci neuronowej MLP w analizie globalnej SHAP konieczne jest
zastosowanie mniejszej próbki badawczej (np. N=100) niż dla modeli drzewiastych
XGBoost i Random Forest (N=1000).
"""
import time
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Rozmiary próbek badane w teście skalowalności
SAMPLE_SIZES = [10, 50, 100, 250, 1000]

# 1. Wczytanie i przygotowanie danych UNSW-NB15 (bez artefaktów TTL)
train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\UNSW_NB15_training-set.csv")
test_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\UNSW_NB15_testing-set.csv")

cols_to_drop = ["label", "attack_cat", "id", "sttl", "dttl", "ct_state_ttl"]
X_train = pd.get_dummies(train_df.drop(columns=cols_to_drop, errors="ignore")).astype('float32')
y_train = train_df["label"]
X_test = pd.get_dummies(test_df.drop(columns=cols_to_drop, errors="ignore")).reindex(columns=X_train.columns, fill_value=0).astype('float32')
y_test = test_df["label"]

scaler = StandardScaler()
X_train_mlp = pd.DataFrame(scaler.fit_transform(X_train.fillna(0)), columns=X_train.columns, index=X_train.index)
X_test_mlp = pd.DataFrame(scaler.transform(X_test.fillna(0)), columns=X_test.columns, index=X_test.index)

# 2. Trening wszystkich trzech modeli (XGBoost, Random Forest, MLP)
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train, y_train)

rf_model = RandomForestClassifier(n_estimators=50, random_state=18, class_weight='balanced', n_jobs=-1)
rf_model.fit(X_train, y_train)

mlp_model = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True)
mlp_model.fit(X_train_mlp, y_train)

# 2b. Weryfikacja modeli - Macierze pomyłek przed testem wydajności XAI
fig_cm, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_ev) in zip(axes, [("XGBoost", xgb_model, X_test), ("Random Forest", rf_model, X_test), ("MLP", mlp_model, X_test_mlp)]):
    y_pred = m_obj.predict(X_ev)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print(f"[Macierz pomyłek {m_name}] TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Attack (1)"])
    disp.plot(cmap="Blues", ax=ax, values_format="d", colorbar=False)
    ax.set_title(f"{m_name} (UNSW-NB15)")
fig_cm.tight_layout()
fig_cm.savefig("confusion_matrix_04_benchmark_unsw.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_cm)

# 3. Inicjalizacja explainerów SHAP
explainer_xgb = shap.TreeExplainer(xgb_model.get_booster())
explainer_rf = shap.TreeExplainer(rf_model)
bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)), random_state=18), 20)
explainer_mlp = shap.KernelExplainer(lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns))[:, 1], bg_mlp)

results = []

# 4a. Pomiar skalowalności SHAP - XGBoost (TreeExplainer)
print("\n=== POMIAR SKALOWALNOŚCI: XGBoost (TreeExplainer) ===")
for n in SAMPLE_SIZES:
    sample_df = X_test.sample(n=n, random_state=18)
    t0 = time.perf_counter()
    _ = explainer_xgb.shap_values(sample_df)
    dt = time.perf_counter() - t0
    results.append({"Model": "XGBoost", "Explainer": "TreeExplainer", "N": n, "Time_s": dt, "ms_per_sample": (dt / n) * 1000})
    print(f"  N={n:4d} -> czas: {dt:7.3f} s ({(dt/n)*1000:6.2f} ms/próbkę)")

# 4b. Pomiar skalowalności SHAP - Random Forest (TreeExplainer)
print("\n=== POMIAR SKALOWALNOŚCI: Random Forest (TreeExplainer) ===")
for n in SAMPLE_SIZES:
    sample_df = X_test.sample(n=n, random_state=18)
    t0 = time.perf_counter()
    _ = explainer_rf.shap_values(sample_df, check_additivity=False)
    dt = time.perf_counter() - t0
    results.append({"Model": "Random Forest", "Explainer": "TreeExplainer", "N": n, "Time_s": dt, "ms_per_sample": (dt / n) * 1000})
    print(f"  N={n:4d} -> czas: {dt:7.3f} s ({(dt/n)*1000:6.2f} ms/próbkę)")

# 4c. Pomiar skalowalności SHAP - MLP (KernelExplainer - degradacja wydajności dla dużych N)
print("\n=== POMIAR SKALOWALNOŚCI: MLP (KernelExplainer - demonstracja narzutu obliczeniowego) ===")
for n in SAMPLE_SIZES:
    sample_df = X_test_mlp.sample(n=n, random_state=18)
    t0 = time.perf_counter()
    _ = explainer_mlp.shap_values(sample_df, nsamples=100, silent=True)
    dt = time.perf_counter() - t0
    results.append({"Model": "MLP", "Explainer": "KernelExplainer", "N": n, "Time_s": dt, "ms_per_sample": (dt / n) * 1000})
    status_note = " <-- KRYTYCZNY NARZUT CZASOWY (nieefektywne w praktyce!)" if n >= 250 else ""
    print(f"  N={n:4d} -> czas: {dt:7.3f} s ({(dt/n)*1000:6.2f} ms/próbkę){status_note}")

# 5. Podsumowanie wyników i wykres skalowalności czasowej
res_df = pd.DataFrame(results)
res_df.to_csv("xai_scalability_results.csv", index=False)

print("\n=== TABELA WYNIKÓW SKALOWALNOŚCI XAI (ZAPISANO DO xai_scalability_results.csv) ===")
pivot_df = res_df.pivot(index="N", columns="Model", values="Time_s")[["XGBoost", "Random Forest", "MLP"]]
print(pivot_df.to_string(float_format=lambda x: f"{x:.3f} s"))

t_xgb_1000 = pivot_df.loc[1000, "XGBoost"]
t_rf_1000 = pivot_df.loc[1000, "Random Forest"]
t_mlp_1000 = pivot_df.loc[1000, "MLP"]
print("\n=== WNIOSEK DO PRACY INŻYNIERSKIEJ ===")
print(f"Dla N=1000 próbek KernelExplainer (MLP) działa {t_mlp_1000 / max(t_xgb_1000, 1e-6):.1f}x wolniej niż TreeExplainer dla XGBoost ({t_mlp_1000:.2f} s vs {t_xgb_1000:.2f} s).")
print("Wynika to z faktu, że TreeExplainer wykorzystuje strukturę drzew decyzyjnych w czasie wielomianowym O(TLD^2),")
print("natomiast model-agnostyczny KernelExplainer musi wielokrotnie próbkować koalicje cech i odpytywać sieć MLP")
print("dla każdej wyjaśnianej obserwacji z osobna. Uzasadnia to redukcję próbki globalnej dla MLP do N=100.")

fig_scale, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(13, 5))
for model_name, marker, color in [("XGBoost", "o", "#1f77b4"), ("Random Forest", "s", "#2ca02c"), ("MLP", "^", "#d62728")]:
    sub = res_df[res_df["Model"] == model_name]
    label = f"{model_name} ({sub['Explainer'].iloc[0]})"
    ax_lin.plot(sub["N"], sub["Time_s"], marker=marker, lw=2, color=color, label=label)
    ax_log.plot(sub["N"], sub["Time_s"], marker=marker, lw=2, color=color, label=label)

ax_lin.set_title("Czas generowania SHAP vs liczba próbek N (skala liniowa)")
ax_lin.set_xlabel("Liczba próbek (N)")
ax_lin.set_ylabel("Czas wykonania [s]")
ax_lin.grid(alpha=0.3)
ax_lin.legend()

ax_log.set_title("Czas generowania SHAP vs liczba próbek N (skala logarytmiczna)")
ax_log.set_xlabel("Liczba próbek (N)")
ax_log.set_ylabel("Czas wykonania [s] (skala log)")
ax_log.set_yscale("log")
ax_log.grid(alpha=0.3, which="both")
ax_log.legend()

fig_scale.tight_layout()
fig_scale.savefig("xai_scalability_comparison.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_scale)

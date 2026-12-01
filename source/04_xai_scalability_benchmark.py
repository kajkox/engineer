from pathlib import Path
import time

import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets"
FIGURES_DIR = ROOT_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)
SAMPLE_SIZES = [10, 50, 100, 250, 1000]

# 1. Wczytanie i przygotowanie danych UNSW-NB15 (bez cech TTL)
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

# 2. Trening modeli (XGBoost, Random Forest, MLP)
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train, y_train)

rf_model = RandomForestClassifier(
    n_estimators=50, random_state=18, class_weight="balanced", n_jobs=-1
)
rf_model.fit(X_train, y_train)

mlp_model = MLPClassifier(
    hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True
)
mlp_model.fit(X_train_mlp, y_train)

# 2b. Weryfikacja macierzami pomyłek
fig_cm, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_ev) in zip(
    axes,
    [("XGBoost", xgb_model, X_test), ("Random Forest", rf_model, X_test), ("MLP", mlp_model, X_test_mlp)],
):
    y_pred = m_obj.predict(X_ev)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print(f"[{m_name}] TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Attack (1)"]).plot(
        cmap="Blues", ax=ax, values_format="d", colorbar=False
    )
    ax.set_title(f"{m_name} (UNSW-NB15)")

fig_cm.tight_layout()
fig_cm.savefig(FIGURES_DIR / "confusion_matrix_04_benchmark_unsw.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_cm)

# 3. Inicjalizacja explainerów SHAP
explainer_xgb = shap.TreeExplainer(xgb_model.get_booster())
explainer_rf = shap.TreeExplainer(rf_model)
bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)), random_state=18), 20)
explainer_mlp = shap.KernelExplainer(
    lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns))[:, 1],
    bg_mlp,
)

results = []

# 4a. Pomiar czasu SHAP - XGBoost (TreeExplainer)
print("\nBenchmark skalowalności SHAP - XGBoost:")
for n in SAMPLE_SIZES:
    sample_df = X_test.sample(n=n, random_state=18)
    t0 = time.perf_counter()
    _ = explainer_xgb.shap_values(sample_df)
    dt = time.perf_counter() - t0
    results.append({
        "Model": "XGBoost",
        "Explainer": "TreeExplainer",
        "N": n,
        "Time_s": dt,
        "ms_per_sample": (dt / n) * 1000,
    })
    print(f"  N={n:4d} -> {dt:7.3f} s ({(dt / n) * 1000:6.2f} ms/próbkę)")

# 4b. Pomiar czasu SHAP - Random Forest (TreeExplainer)
print("\nBenchmark skalowalności SHAP - Random Forest:")
for n in SAMPLE_SIZES:
    sample_df = X_test.sample(n=n, random_state=18)
    t0 = time.perf_counter()
    _ = explainer_rf.shap_values(sample_df, check_additivity=False)
    dt = time.perf_counter() - t0
    results.append({
        "Model": "Random Forest",
        "Explainer": "TreeExplainer",
        "N": n,
        "Time_s": dt,
        "ms_per_sample": (dt / n) * 1000,
    })
    print(f"  N={n:4d} -> {dt:7.3f} s ({(dt / n) * 1000:6.2f} ms/próbkę)")

# 4c. Pomiar czasu SHAP - MLP (KernelExplainer)
print("\nBenchmark skalowalności SHAP - MLP:")
for n in SAMPLE_SIZES:
    sample_df = X_test_mlp.sample(n=n, random_state=18)
    t0 = time.perf_counter()
    _ = explainer_mlp.shap_values(sample_df, nsamples=100, silent=True)
    dt = time.perf_counter() - t0
    results.append({
        "Model": "MLP",
        "Explainer": "KernelExplainer",
        "N": n,
        "Time_s": dt,
        "ms_per_sample": (dt / n) * 1000,
    })
    print(f"  N={n:4d} -> {dt:7.3f} s ({(dt / n) * 1000:6.2f} ms/próbkę)")

# 5. Zapis wyników do CSV i generowanie wykresu skalowalności
res_df = pd.DataFrame(results)
res_df.to_csv("xai_scalability_results.csv", index=False)

pivot_df = res_df.pivot(index="N", columns="Model", values="Time_s")[
    ["XGBoost", "Random Forest", "MLP"]
]
print("\nZestawienie czasu generowania SHAP [s]:")
print(pivot_df.to_string(float_format=lambda x: f"{x:.3f}"))

fig_scale, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(13, 5))
plot_styles = [
    ("XGBoost", "o", "#1f77b4"),
    ("Random Forest", "s", "#2ca02c"),
    ("MLP", "^", "#d62728"),
]
for model_name, marker, color in plot_styles:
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
fig_scale.savefig(FIGURES_DIR / "xai_scalability_comparison.png", bbox_inches="tight", dpi=300)
plt.show()
plt.close(fig_scale)

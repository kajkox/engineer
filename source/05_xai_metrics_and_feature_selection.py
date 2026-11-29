"""Kompleksowa ewaluacja metryk jakości XAI (spójność, stabilność, wierność)
oraz selekcji cech opartej na wartościach SHAP (SHAP Feature Selection).

Skrypt realizuje wszystkie punkty zadeklarowane w celu pracy inżynierskiej (Uwaga 1 i 3 promotora):
1. Selekcja cech (Top-K wg globalnego |SHAP|) + wpływ na F1, czas treningu i macierze pomyłek
   dla wszystkich trzech modeli (XGBoost, Random Forest, MLP).
2. Spójność wyjaśnień (Consistency): indeks Jaccarda Top-5/Top-10 oraz korelacja rang Spearmana
   pomiędzy SHAP a LIME (na próbie obserwacji, a nie tylko jednym pakiecie).
3. Stabilność wyjaśnień (Stability): powtarzalność wyjaśnień względem ziarna losowości
   oraz niewielkich perturbacji wejścia N(0, 0.01*sigma).
4. Wierność wyjaśnień (Faithfulness): dopasowanie lokalnego surogatu LIME (R^2) oraz krzywa
   degradacji prawdopodobieństwa ataku po zamaskowaniu najważniejszych cech (Feature Deletion).
"""
import time
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, f1_score, precision_score, recall_score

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

# 2. Trening modeli bazowych (pełny zestaw cech bez TTL) i Macierze Pomyłek
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
xgb_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
xgb_model.fit(X_train, y_train)

rf_model = RandomForestClassifier(n_estimators=50, random_state=18, class_weight='balanced', n_jobs=-1)
rf_model.fit(X_train, y_train)

mlp_model = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True)
mlp_model.fit(X_train_mlp, y_train)

fig_base_cm, axes_base = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, m_obj, X_ev) in zip(axes_base, [("XGBoost", xgb_model, X_test), ("Random Forest", rf_model, X_test), ("MLP", mlp_model, X_test_mlp)]):
    y_pred = m_obj.predict(X_ev)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    print(f"\n=== MACIERZ POMYŁEK (05 Pełny zbiór cech bez TTL - {m_name}) ===")
    print(cm)
    print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp} | F1(Attack): {f1_score(y_test, y_pred):.4f}")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Attack (1)"])
    disp.plot(cmap="Blues", ax=ax, values_format="d", colorbar=False)
    ax.set_title(f"{m_name} (Wszystkie {X_train.shape[1]} cech)")
fig_base_cm.tight_layout()
fig_base_cm.savefig("confusion_matrix_05_full_features_unsw.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_base_cm)

# 3. Selekcja cech oparta na wartościach SHAP (SHAP Feature Selection - Top-K vs Losowy punkt odniesienia)
print("\n=== SELEKCJA CECH OPARTA NA WARTOŚCIACH SHAP (NA WYDZIELONYM ZBIORZE WALIDACYJNYM) ===")
# Aby uniknąć zarówno przeuczenia na próbie uczącej, jak i wycieku informacji ze zbioru testowego (X_test),
# ze zbioru treningowego X_train wydzielamy 20% stratyfikowany podzbiór walidacyjny X_val (niewidziany podczas uczenia).
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=18
)
scale_weight_sub = (y_subtrain == 0).sum() / (y_subtrain == 1).sum()
xgb_rank_model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight_sub)
xgb_rank_model.fit(X_subtrain, y_subtrain)

explainer_rank = shap.TreeExplainer(xgb_rank_model.get_booster())
shap_vals_val = explainer_rank.shap_values(X_val)

mean_abs_shap = np.abs(shap_vals_val).mean(axis=0)
shap_ranking = pd.Series(mean_abs_shap, index=X_train.columns).sort_values(ascending=False)

# Explainer dla pełnego modelu bazowego XGBoost (używany w dalszej ocenie spójności, stabilności i wierności)
explainer_xgb = shap.TreeExplainer(xgb_model.get_booster())

print(f"\nPodzbiór do wyznaczenia rankingu SHAP: X_val = {len(X_val)} rekordów (20% z X_train={len(X_train)}, bez udziału X_test)")
print("Top 20 najważniejszych cech wg średniego |SHAP| na zbiorze walidacyjnym (po usunięciu artefaktów TTL):")
for rank_idx, (feat_name, val) in enumerate(shap_ranking.head(20).items(), 1):
    print(f"  {rank_idx:2d}. {feat_name:<25} : mean(|SHAP|) = {val:.4f}")

k_list = [5, 10, 20, 30, 50, X_train.shape[1]]
n_random_trials = 5
fs_rows = []
top20_models = {}

for k in k_list:
    selected_cols = shap_ranking.head(k).index.tolist()
    X_tr_k = X_train[selected_cols]
    X_te_k = X_test[selected_cols]

    scaler_k = StandardScaler()
    X_tr_mlp_k = scaler_k.fit_transform(X_tr_k.fillna(0))
    X_te_mlp_k = scaler_k.transform(X_te_k.fillna(0))

    # XGBoost Top-K (SHAP)
    t0 = time.perf_counter()
    m_xgb = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
    m_xgb.fit(X_tr_k, y_train)
    t_xgb = time.perf_counter() - t0
    p_xgb = m_xgb.predict(X_te_k)
    cm_xgb = confusion_matrix(y_test, p_xgb, labels=[0, 1])

    # Random Forest Top-K (SHAP)
    t0 = time.perf_counter()
    m_rf = RandomForestClassifier(n_estimators=50, random_state=18, class_weight='balanced', n_jobs=-1)
    m_rf.fit(X_tr_k, y_train)
    t_rf = time.perf_counter() - t0
    p_rf = m_rf.predict(X_te_k)
    cm_rf = confusion_matrix(y_test, p_rf, labels=[0, 1])

    # MLP Top-K (SHAP)
    t0 = time.perf_counter()
    m_mlp = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True)
    m_mlp.fit(X_tr_mlp_k, y_train)
    t_mlp = time.perf_counter() - t0
    p_mlp = m_mlp.predict(X_te_mlp_k)
    cm_mlp = confusion_matrix(y_test, p_mlp, labels=[0, 1])

    # Punkt odniesienia: losowy wybór K cech (średnia i odch. std. z R=5 losowań)
    if k < X_train.shape[1]:
        rand_f1 = {"XGBoost": [], "Random Forest": [], "MLP": []}
        all_cols = X_train.columns.to_numpy()
        for trial in range(n_random_trials):
            rng_fs = np.random.default_rng(1800 + k * 10 + trial)
            rand_cols = rng_fs.choice(all_cols, size=k, replace=False).tolist()
            X_tr_r = X_train[rand_cols]
            X_te_r = X_test[rand_cols]

            sc_r = StandardScaler()
            X_tr_mlp_r = sc_r.fit_transform(X_tr_r.fillna(0))
            X_te_mlp_r = sc_r.transform(X_te_r.fillna(0))

            m_xgb_r = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
            m_xgb_r.fit(X_tr_r, y_train)
            rand_f1["XGBoost"].append(f1_score(y_test, m_xgb_r.predict(X_te_r)))

            m_rf_r = RandomForestClassifier(n_estimators=50, random_state=18, class_weight='balanced', n_jobs=-1)
            m_rf_r.fit(X_tr_r, y_train)
            rand_f1["Random Forest"].append(f1_score(y_test, m_rf_r.predict(X_te_r)))

            m_mlp_r = MLPClassifier(hidden_layer_sizes=(50,), max_iter=100, random_state=18, early_stopping=True)
            m_mlp_r.fit(X_tr_mlp_r, y_train)
            rand_f1["MLP"].append(f1_score(y_test, m_mlp_r.predict(X_te_mlp_r)))
    else:
        rand_f1 = {
            "XGBoost": [f1_score(y_test, p_xgb)],
            "Random Forest": [f1_score(y_test, p_rf)],
            "MLP": [f1_score(y_test, p_mlp)],
        }

    for m_name, preds, cm_k, train_t in [
        ("XGBoost", p_xgb, cm_xgb, t_xgb),
        ("Random Forest", p_rf, cm_rf, t_rf),
        ("MLP", p_mlp, cm_mlp, t_mlp),
    ]:
        tn, fp, fn, tp = cm_k.ravel()
        fs_rows.append({
            "K_features": k,
            "Model": m_name,
            "F1_Attack": f1_score(y_test, preds),
            "F1_Random_mean": float(np.mean(rand_f1[m_name])),
            "F1_Random_std": float(np.std(rand_f1[m_name])),
            "Precision_Attack": precision_score(y_test, preds),
            "Recall_Attack": recall_score(y_test, preds),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Train_time_s": train_t,
        })

    if k == 20:
        top20_models = {"XGBoost": cm_xgb, "Random Forest": cm_rf, "MLP": cm_mlp}

    print(
        f"  Top-{k:<3d} cech -> SHAP F1: XGB={fs_rows[-3]['F1_Attack']:.4f} (Rand={fs_rows[-3]['F1_Random_mean']:.4f}), "
        f"RF={fs_rows[-2]['F1_Attack']:.4f} (Rand={fs_rows[-2]['F1_Random_mean']:.4f}), "
        f"MLP={fs_rows[-1]['F1_Attack']:.4f} (Rand={fs_rows[-1]['F1_Random_mean']:.4f})"
    )

fs_df = pd.DataFrame(fs_rows)
fs_df.to_csv("shap_feature_selection_results.csv", index=False)

# Wykres macierzy pomyłek dla modeli wytrenowanych wyłącznie na Top-20 cechach SHAP
fig_top20, axes_20 = plt.subplots(1, 3, figsize=(16, 5))
for ax, (m_name, cm_20) in zip(axes_20, top20_models.items()):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_20, display_labels=["Normal (0)", "Attack (1)"])
    disp.plot(cmap="Blues", ax=ax, values_format="d", colorbar=False)
    ax.set_title(f"{m_name} (Tylko Top-20 cech SHAP)")
fig_top20.tight_layout()
fig_top20.savefig("confusion_matrix_05_top20_shap_unsw.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_top20)

# Wykres krzywej selekcji cech (F1 dla Top-K SHAP vs losowy wybór K cech oraz czas treningu)
fig_fs, (ax_f1, ax_time) = plt.subplots(1, 2, figsize=(13.5, 5.2))
for m_name, marker, color in [("XGBoost", "o", "#1f77b4"), ("Random Forest", "s", "#2ca02c"), ("MLP", "^", "#d62728")]:
    sub = fs_df[fs_df["Model"] == m_name]
    ax_f1.plot(sub["K_features"], sub["F1_Attack"], marker=marker, lw=2.2, color=color, label=f"{m_name} (Top-K SHAP)")
    ax_f1.plot(
        sub["K_features"], sub["F1_Random_mean"],
        marker=marker, lw=1.5, ls="--", alpha=0.75, color=color,
        label=f"{m_name} (Losowe K - odniesienie)"
    )
    ax_time.plot(sub["K_features"], sub["Train_time_s"], marker=marker, lw=2, color=color, label=m_name)

ax_f1.set_title("Selekcja cech Top-K wg SHAP vs losowy wybór K cech")
ax_f1.set_xlabel("Liczba wybranych cech (K)")
ax_f1.set_ylabel("F1-score (Attack)")
ax_f1.grid(alpha=0.3)
ax_f1.legend(fontsize=8.5, loc="lower right")

ax_time.set_title("Wpływ selekcji cech SHAP (Top-K) na czas treningu")
ax_time.set_xlabel("Liczba wybranych najważniejszych cech wg SHAP (K)")
ax_time.set_ylabel("Czas treningu modelu [s]")
ax_time.grid(alpha=0.3)
ax_time.legend()

fig_fs.tight_layout()
fig_fs.savefig("shap_feature_selection_curve.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_fs)

# 4. Metryka spójności wyjaśnień (Consistency: SHAP vs LIME oraz między modelami na N=15 pakietach)
print("\n=== METRYKA SPÓJNOŚCI WYJAŚNIEŃ (CONSISTENCY: SHAP vs LIME, N=15 OBSERWACJI) ===")
attack_indices = np.where(y_test.values == 1)[0]
rng = np.random.default_rng(18)
eval_indices = rng.choice(attack_indices, size=15, replace=False)

explainer_rf = shap.TreeExplainer(rf_model)
bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(3000, len(X_train_mlp)), random_state=18), 15)
explainer_mlp = shap.KernelExplainer(
    lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns))[:, 1],
    bg_mlp
)

X_train_lime_sub = X_train.sample(n=min(20000, len(X_train)), random_state=18).values
X_train_mlp_lime_sub = X_train_mlp.sample(n=min(20000, len(X_train_mlp)), random_state=18).values

lime_tree = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_lime_sub,
    feature_names=X_train.columns.tolist(),
    class_names=['Normal', 'Attack'],
    mode='classification',
    random_state=18,
    discretize_continuous=False
)
lime_mlp_exp = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_mlp_lime_sub,
    feature_names=X_train.columns.tolist(),
    class_names=['Normal', 'Attack'],
    mode='classification',
    random_state=18,
    discretize_continuous=False
)


def jaccard_topk(arr_a: np.ndarray, arr_b: np.ndarray, k: int = 10) -> float:
    top_a = set(np.argsort(np.abs(arr_a))[-k:])
    top_b = set(np.argsort(np.abs(arr_b))[-k:])
    return len(top_a & top_b) / len(top_a | top_b)


def lime_weights_vector(lime_exp_obj, n_features: int) -> np.ndarray:
    vec = np.zeros(n_features, dtype=np.float64)
    for feat_idx, w in lime_exp_obj.local_exp[1]:
        vec[feat_idx] = w
    return vec


consistency_records = []
cached_explanations = {}
n_feats = X_train.shape[1]

for idx in eval_indices:
    x_row_df = X_test.iloc[idx:idx+1]
    x_mlp_df = X_test_mlp.iloc[idx:idx+1]

    # SHAP vectors
    s_xgb = explainer_xgb.shap_values(x_row_df)[0]
    s_rf_raw = explainer_rf.shap_values(x_row_df, check_additivity=False)
    s_rf = (s_rf_raw[1][0] if isinstance(s_rf_raw, list) else s_rf_raw[0, :, 1])
    s_mlp = explainer_mlp.shap_values(x_mlp_df, nsamples=150, silent=True)[0]

    # LIME vectors (wszystkie cechy w celu policzenia korelacji Spearmana oraz Top-K)
    l_xgb_exp = lime_tree.explain_instance(x_row_df.values[0], xgb_model.predict_proba, num_features=n_feats, num_samples=1000)
    l_rf_exp = lime_tree.explain_instance(
        x_row_df.values[0],
        lambda x: rf_model.predict_proba(pd.DataFrame(x, columns=X_train.columns)),
        num_features=n_feats,
        num_samples=1000
    )
    l_mlp_exp_inst = lime_mlp_exp.explain_instance(
        x_mlp_df.values[0],
        lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns)),
        num_features=n_feats,
        num_samples=1000
    )

    l_xgb = lime_weights_vector(l_xgb_exp, n_feats)
    l_rf = lime_weights_vector(l_rf_exp, n_feats)
    l_mlp = lime_weights_vector(l_mlp_exp_inst, n_feats)

    cached_explanations[("XGBoost", idx)] = (s_xgb, l_xgb)
    cached_explanations[("Random Forest", idx)] = (s_rf, l_rf)
    cached_explanations[("MLP", idx)] = (s_mlp, l_mlp)

    for m_name, s_vec, l_vec, l_obj in [
        ("XGBoost", s_xgb, l_xgb, l_xgb_exp),
        ("Random Forest", s_rf, l_rf, l_rf_exp),
        ("MLP", s_mlp, l_mlp, l_mlp_exp_inst),
    ]:
        rho, _ = spearmanr(np.abs(s_vec), np.abs(l_vec))
        consistency_records.append({
            "Model": m_name,
            "Sample_idx": idx,
            "Jaccard_Top5": jaccard_topk(s_vec, l_vec, 5),
            "Jaccard_Top10": jaccard_topk(s_vec, l_vec, 10),
            "Spearman_abs": float(rho) if not np.isnan(rho) else 0.0,
            "LIME_R2_Fidelity": float(l_obj.score),
        })

cons_df = pd.DataFrame(consistency_records)
cons_summary = cons_df.groupby("Model")[["Jaccard_Top5", "Jaccard_Top10", "Spearman_abs", "LIME_R2_Fidelity"]].agg(["mean", "std"])
print("\nPodsumowanie spójności (SHAP vs LIME) oraz lokalnej wierności surogatu LIME (R^2):")
print(cons_summary.to_string())

# 5. Metryka stabilności wyjaśnień (Stability: powtarzalność dla R=10 uruchomień i zaburzeń)
print("\n=== METRYKA STABILNOŚCI WYJAŚNIEŃ (STABILITY: R=10 POWTÓRZEŃ) ===")
ref_idx = 65834
x_ref = X_test.iloc[ref_idx:ref_idx+1].copy()
x_ref_mlp = X_test_mlp.iloc[ref_idx:ref_idx+1].copy()

# Identyfikacja cech ciągłych (pomijamy binarne flagi One-Hot 0/1 przy dodawaniu szumu Gaussa)
is_continuous = np.array([X_train[col].nunique() > 2 for col in X_train.columns], dtype=bool)
feat_std = X_test.std(axis=0).values * is_continuous
feat_std_mlp = X_test_mlp.std(axis=0).values * is_continuous

stability_rows = []
n_repeats = 10

for m_name in ["XGBoost", "Random Forest", "MLP"]:
    shap_seed_runs, lime_seed_runs = [], []
    shap_pert_runs, lime_pert_runs = [], []
    for r in range(n_repeats):
        noise_rng = np.random.default_rng(100 + r)
        delta = noise_rng.normal(0.0, 0.01, size=n_feats) * (feat_std_mlp if m_name == "MLP" else feat_std)
        if m_name == "XGBoost":
            # Powtarzalność algorytmiczna (ten sam pakiet, różne random_state)
            s_seed = explainer_xgb.shap_values(x_ref)[0]
            l_tr = lime.lime_tabular.LimeTabularExplainer(
                training_data=X_train_lime_sub, feature_names=X_train.columns.tolist(),
                class_names=['Normal', 'Attack'], mode='classification',
                random_state=18 + r, discretize_continuous=False
            )
            l_seed = lime_weights_vector(l_tr.explain_instance(x_ref.values[0], xgb_model.predict_proba, num_features=n_feats, num_samples=1000), n_feats)

            # Stabilność perturbacyjna (zaburzenie cech ciągłych N(0, 0.01*sigma))
            x_pert = pd.DataFrame(x_ref.values + delta, columns=X_train.columns).astype('float32')
            s_pert = explainer_xgb.shap_values(x_pert)[0]
            l_pert = lime_weights_vector(l_tr.explain_instance(x_pert.values[0], xgb_model.predict_proba, num_features=n_feats, num_samples=1000), n_feats)
        elif m_name == "Random Forest":
            s_raw_s = explainer_rf.shap_values(x_ref, check_additivity=False)
            s_seed = s_raw_s[1][0] if isinstance(s_raw_s, list) else s_raw_s[0, :, 1]
            l_tr = lime.lime_tabular.LimeTabularExplainer(
                training_data=X_train_lime_sub, feature_names=X_train.columns.tolist(),
                class_names=['Normal', 'Attack'], mode='classification',
                random_state=18 + r, discretize_continuous=False
            )
            l_seed = lime_weights_vector(
                l_tr.explain_instance(x_ref.values[0], lambda x: rf_model.predict_proba(pd.DataFrame(x, columns=X_train.columns)), num_features=n_feats, num_samples=1000),
                n_feats
            )

            x_pert = pd.DataFrame(x_ref.values + delta, columns=X_train.columns).astype('float32')
            s_raw_p = explainer_rf.shap_values(x_pert, check_additivity=False)
            s_pert = s_raw_p[1][0] if isinstance(s_raw_p, list) else s_raw_p[0, :, 1]
            l_pert = lime_weights_vector(
                l_tr.explain_instance(x_pert.values[0], lambda x: rf_model.predict_proba(pd.DataFrame(x, columns=X_train.columns)), num_features=n_feats, num_samples=1000),
                n_feats
            )
        else:
            np.random.seed(18 + r)
            s_seed = explainer_mlp.shap_values(x_ref_mlp, nsamples=300, silent=True)[0]
            l_tr = lime.lime_tabular.LimeTabularExplainer(
                training_data=X_train_mlp_lime_sub, feature_names=X_train.columns.tolist(),
                class_names=['Normal', 'Attack'], mode='classification',
                random_state=18 + r, discretize_continuous=False
            )
            l_seed = lime_weights_vector(
                l_tr.explain_instance(x_ref_mlp.values[0], lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns)), num_features=n_feats, num_samples=1000),
                n_feats
            )

            x_pert = pd.DataFrame(x_ref_mlp.values + delta, columns=X_train.columns)
            s_pert = explainer_mlp.shap_values(x_pert, nsamples=300, silent=True)[0]
            l_pert = lime_weights_vector(
                l_tr.explain_instance(x_pert.values[0], lambda x: mlp_model.predict_proba(pd.DataFrame(x, columns=X_train.columns)), num_features=n_feats, num_samples=1000),
                n_feats
            )
        shap_seed_runs.append(s_seed)
        lime_seed_runs.append(l_seed)
        shap_pert_runs.append(s_pert)
        lime_pert_runs.append(l_pert)

    for method_name, s_runs, p_runs in [("SHAP", shap_seed_runs, shap_pert_runs), ("LIME", lime_seed_runs, lime_pert_runs)]:
        j_seed = [jaccard_topk(s_runs[0], s_runs[r], 10) for r in range(1, n_repeats)]
        j_pert = [jaccard_topk(p_runs[0], p_runs[r], 10) for r in range(1, n_repeats)]
        arr_p = np.vstack(p_runs)
        top10_idx = np.argsort(np.abs(p_runs[0]))[-10:]
        mean_std_top10 = float(np.std(arr_p[:, top10_idx], axis=0).mean())
        stability_rows.append({
            "Model": m_name,
            "Method": method_name,
            "Seed_Repeatability_Jaccard_Top10": float(np.mean(j_seed)),
            "Stability_Jaccard_Top10_mean": float(np.mean(j_pert)),
            "Stability_Jaccard_Top10_std": float(np.std(j_pert)),
            "Top10_Weight_Std": mean_std_top10,
        })

stab_df = pd.DataFrame(stability_rows)
print("\nTabela stabilności wyjaśnień (powtarzalność ziarna losowości oraz perturbacja cech ciągłych):")
print(stab_df.to_string(index=False))

# 6. Metryka wierności wyjaśnień (Faithfulness: test Feature Deletion / Masking względem klasy Normal)
print("\n=== METRYKA WIERNOŚCI WYJAŚNIEŃ (FAITHFULNESS: FEATURE DELETION TEST) ===")
deletion_steps = [0, 1, 3, 5, 10]
# Poziom odniesienia (neutralizacja cechy ataku) = mediana/średnia ruchu normalnego (klasa 0)
normal_mask = (y_train.values == 0)
baseline_vals_tree = X_train.iloc[normal_mask].median(axis=0).values
baseline_vals_mlp = X_train_mlp.iloc[normal_mask].median(axis=0).values

faith_rows = []
for step_k in deletion_steps:
    for m_name, m_obj, is_mlp in [("XGBoost", xgb_model, False), ("Random Forest", rf_model, False), ("MLP", mlp_model, True)]:
        probs_shap, probs_lime, probs_rand = [], [], []
        for i_pos, idx in enumerate(eval_indices[:15]):
            base_row = (X_test_mlp.iloc[idx].values if is_mlp else X_test.iloc[idx].values).copy()
            ref_mean = baseline_vals_mlp if is_mlp else baseline_vals_tree

            if step_k == 0:
                p0 = float(m_obj.predict_proba(pd.DataFrame([base_row], columns=X_train.columns))[0, 1])
                probs_shap.append(p0)
                probs_lime.append(p0)
                probs_rand.append(p0)
                continue

            # Pobranie obliczonych wektorów SHAP i LIME dla danej obserwacji
            s_vec, l_vec = cached_explanations[(m_name, idx)]

            top_shap_idx = np.argsort(s_vec)[-step_k:]
            top_lime_idx = np.argsort(l_vec)[-step_k:]
            rand_idx = rng.choice(n_feats, size=step_k, replace=False)

            for idx_set, bucket in [(top_shap_idx, probs_shap), (top_lime_idx, probs_lime), (rand_idx, probs_rand)]:
                masked = base_row.copy()
                masked[idx_set] = ref_mean[idx_set]
                df_masked = pd.DataFrame([masked], columns=X_train.columns)
                if not is_mlp:
                    df_masked = df_masked.astype('float32')
                bucket.append(float(m_obj.predict_proba(df_masked)[0, 1]))

        faith_rows.append({
            "Model": m_name,
            "Masked_Top_K": step_k,
            "P_Attack_SHAP": float(np.mean(probs_shap)),
            "P_Attack_LIME": float(np.mean(probs_lime)),
            "P_Attack_Random": float(np.mean(probs_rand)),
        })

faith_df = pd.DataFrame(faith_rows)
faith_df.to_csv("xai_faithfulness_deletion_results.csv", index=False)
cons_df.to_csv("xai_consistency_results.csv", index=False)
stab_df.to_csv("xai_stability_results.csv", index=False)

print("\nWyniki testu wierności (Feature Deletion - szybszy spadek P(Attack) oznacza wyższą wierność):")
print(faith_df.to_string(index=False))

# Wykres podsumowujący stabilność (Jaccard Top-10) oraz wierność (Feature Deletion dla XGBoost i RF)
fig_metrics, (ax_stab, ax_faith) = plt.subplots(1, 2, figsize=(13, 5))

models_order = ["XGBoost", "Random Forest", "MLP"]
x_pos = np.arange(len(models_order))
width = 0.35
shap_stab_vals = [stab_df[(stab_df["Model"] == m) & (stab_df["Method"] == "SHAP")]["Stability_Jaccard_Top10_mean"].iloc[0] for m in models_order]
lime_stab_vals = [stab_df[(stab_df["Model"] == m) & (stab_df["Method"] == "LIME")]["Stability_Jaccard_Top10_mean"].iloc[0] for m in models_order]

ax_stab.bar(x_pos - width/2, shap_stab_vals, width, label="SHAP", color="#1f77b4")
ax_stab.bar(x_pos + width/2, lime_stab_vals, width, label="LIME", color="#ff7f0e")
ax_stab.set_xticks(x_pos)
ax_stab.set_xticklabels(models_order)
ax_stab.set_ylim(0, 1.1)
ax_stab.set_ylabel("Średni indeks Jaccarda (Top-10)")
ax_stab.set_title("Stabilność wyjaśnień przy perturbacji wejścia (R=10)")
ax_stab.grid(axis="y", alpha=0.3)
ax_stab.legend()

sub_faith_xgb = faith_df[faith_df["Model"] == "XGBoost"]
ax_faith.plot(sub_faith_xgb["Masked_Top_K"], sub_faith_xgb["P_Attack_SHAP"], marker="o", lw=2, label="SHAP (XGBoost)", color="#1f77b4")
ax_faith.plot(sub_faith_xgb["Masked_Top_K"], sub_faith_xgb["P_Attack_LIME"], marker="s", lw=2, label="LIME (XGBoost)", color="#ff7f0e")
ax_faith.plot(sub_faith_xgb["Masked_Top_K"], sub_faith_xgb["P_Attack_Random"], marker="^", lw=1.5, ls="--", label="Losowe cechy (punkt odniesienia)", color="#7f7f7f")
ax_faith.set_xlabel("Liczba zamaskowanych najważniejszych cech (k)")
ax_faith.set_ylabel("Średnie P(Attack) po zamaskowaniu cech")
ax_faith.set_title("Wierność wyjaśnień (Feature Deletion Test)")
ax_faith.grid(alpha=0.3)
ax_faith.legend()

fig_metrics.tight_layout()
fig_metrics.savefig("xai_faithfulness_and_stability.png", bbox_inches='tight', dpi=300)
plt.show()
plt.close(fig_metrics)

import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

# 1. Wczytanie pełnych danych (bez usuwania sttl!)
train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\UNSW_NB15_training-set.csv")
test_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\UNSW_NB15_testing-set.csv")

cols_to_drop = ["label", "attack_cat", "id"]
X_train = train_df.drop(columns=cols_to_drop, errors="ignore")
y_train = train_df["label"]
X_test = test_df.drop(columns=cols_to_drop, errors="ignore")
y_test = test_df["label"]

# 2. Preprocesing (One-Hot Encoding)
X_train_encoded = pd.get_dummies(X_train)
X_test_encoded = pd.get_dummies(X_test).reindex(columns=X_train_encoded.columns, fill_value=0)
X_train_encoded = X_train_encoded.astype('float32')
X_test_encoded = X_test_encoded.astype('float32')

# 3. Trening bazowego modelu z balansem klas
scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
model = xgb.XGBClassifier(random_state=18, n_estimators=50, scale_pos_weight=scale_weight)
model.fit(X_train_encoded, y_train)

# 4. Generowanie SHAP (Odkrycie artefaktu sttl)
print("Generowanie globalnego SHAP...")
booster = model.get_booster()
explainer = shap.TreeExplainer(booster)
X_sample = X_test_encoded.sample(n=1000, random_state=18)  # <- Zmiana: losowe 1000 próbek dla SHAP

shap_values = explainer.shap_values(X_sample)
shap.summary_plot(shap_values, X_sample, show=False)
plt.tight_layout()
plt.savefig("shap_global.png", bbox_inches='tight', dpi=300)
plt.show()
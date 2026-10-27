import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.metrics import classification_report, confusion_matrix

def load_and_preprocess_data(train_path, test_path, drop_columns):
    """
    Krok 1: Wczytanie danych, usunięcie wycieków (data leakage) i One-Hot Encoding.
    W pracy inżynierskiej to będzie Twój moduł przygotowania danych.
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Rozdzielenie cech (X) od etykiet (y) i usunięcie zbędnych kolumn
    X_train = train_df.drop(columns=drop_columns, errors="ignore")
    y_train = train_df["label"]
    
    X_test = test_df.drop(columns=drop_columns, errors="ignore")
    y_test = test_df["label"]

    # Kodowanie zmiennych kategorycznych (One-Hot Encoding)
    X_train_encoded = pd.get_dummies(X_train)
    X_test_encoded = pd.get_dummies(X_test)

    # Wyrównanie kolumn (zabezpieczenie przed brakującymi kategoriami w zbiorze testowym)
    X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)

    # Rzutowanie na float32 (wymagane przez optymalizacje C++ w XGBoost/SHAP)
    X_train_encoded = X_train_encoded.astype('float32')
    X_test_encoded = X_test_encoded.astype('float32')

    return X_train_encoded, X_test_encoded, y_train, y_test

def train_xgboost_model(X_train, y_train, random_seed=18):
    """
    Krok 2: Ustalenie wag dla niezbalansowanego zbioru i trening klasyfikatora.
    """
    neg_class_count = (y_train == 0).sum()
    pos_class_count = (y_train == 1).sum()
    scale_weight = neg_class_count / pos_class_count

    model = xgb.XGBClassifier(
        random_state=random_seed, 
        n_estimators=50, 
        scale_pos_weight=scale_weight
    )
    model.fit(X_train, y_train)
    
    return model

def evaluate_model(model, X_test, y_test):
    """
    Krok 3: Walidacja skuteczności modelu na danych testowych.
    """
    y_pred = model.predict(X_test)
    
    print("\n--- RAPORT Z KLASYFIKACJI ---")
    print(classification_report(y_test, y_pred))
    
    print("--- MACIERZ BŁĘDÓW ---")
    print(confusion_matrix(y_test, y_pred))

def generate_global_shap(model, X_test_sample):
    """
    Krok 4: Ekstrakcja wyjaśnień globalnych za pomocą SHAP.
    Wymaga surowego boostera w przypadku nowszych wersji biblioteki XGBoost.
    """
    print("\nGenerowanie wyjaśnień SHAP...")
    booster = model.get_booster()
    explainer = shap.TreeExplainer(booster)
    
    shap_values = explainer.shap_values(X_test_sample)
    shap.summary_plot(shap_values, X_test_sample)
    
    return shap_values

# --- GŁÓWNY BLOK WYKONAWCZY (Main Pipeline) ---
if __name__ == "__main__":
    # Ścieżki do plików
    TRAIN_CSV = "datasets\\UNSW_NB15\\UNSW_NB15_training-set.csv"
    TEST_CSV = "datasets\\UNSW_NB15\\UNSW_NB15_testing-set.csv"
    
    # Kolumny do usunięcia (zapobieganie wyciekom danych)
    # W przyszłości dodasz tu "sttl", żeby sprawdzić jak model poradzi sobie bez artefaktu
    COLS_TO_DROP = ["label", "attack_cat", "id"]

    # Wywołanie chronologiczne
    X_train, X_test, y_train, y_test = load_and_preprocess_data(TRAIN_CSV, TEST_CSV, COLS_TO_DROP)
    
    xgb_model = train_xgboost_model(X_train, y_train)
    
    evaluate_model(xgb_model, X_test, y_test)
    
    # Do SHAPa bierzemy tylko 1000 pierwszych próbek dla wydajności
    generate_global_shap(xgb_model, X_test.iloc[:1000])
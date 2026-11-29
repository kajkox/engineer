# Skrypty wykorzystane w implementacji i ich cele oraz wyniki

Wszystkie skrypty są w pełni zintegrowane z systemem pomiarowym `source/measurement` (uruchamianym przez `python source/measure.py <nr_skryptu>` lub `python source/measure.py --all`) oraz weryfikują modele za pomocą macierzy pomyłek (`confusion_matrix` + `ConfusionMatrixDisplay`).

---

## Seria 01–05: Zbiór UNSW-NB15

### Skrypt 01 (`01_baseline_and_global_xai.py`)
* **Cel eksperymentu**: Trening bazowych modeli (**XGBoost**, **Random Forest**, **MLP**) na surowych danych UNSW-NB15 (bez usuwania `sttl`), weryfikacja macierzami pomyłek i wygenerowanie globalnych wyjaśnień SHAP (`summary_plot`) dla wszystkich trzech algorytmów.
* **Wynik eksperymentu**: Wykrycie za pomocą globalnego SHAP artefaktu syntetycznego ruchu sieciowego (`sttl`), który silnie dominuje proces decyzyjny przed oczyszczeniem zbioru.

### Skrypt 02 (`02_local_xai_comparison.py`)
* **Cel eksperymentu**: Usunięcie artefaktów z rodziny TTL (`sttl`, `dttl`, `ct_state_ttl`), trening oczyszczonych modeli (**XGBoost**, **Random Forest**, **MLP**), weryfikacja macierzami pomyłek oraz porównanie lokalnych wyjaśnień **SHAP (`waterfall_plot`)** i **LIME** na tym samym pakiecie sieciowym (`instance_idx = 65834`).
* **Wynik eksperymentu**: Porównanie charakteru lokalnych wyjaśnień SHAP i LIME pomiędzy trzema rodzinami klasyfikatorów na oczyszczonym zbiorze danych.

### Skrypt 03 (`03_kfold_statistical_evaluation.py`)
* **Cel eksperymentu**: Ostateczna ocena skuteczności **XGBoost**, **Random Forest** oraz **MLP** z użyciem 5-krotnej stratyfikowanej walidacji krzyżowej (`StratifiedKFold`), sumarycznych macierzy pomyłek (*Out-of-Fold*) oraz testu t-Studenta dla prób zależnych.
* **Wynik eksperymentu**: Potwierdzenie istotności statystycznej różnic skuteczności modeli oraz pełny rozkład błędów `TN, FP, FN, TP`.

### Skrypt 04 (`04_xai_scalability_benchmark.py`)
* **Cel eksperymentu**: Pomiar skalowalności czasowej i narzutu obliczeniowego metod wyjaśnialności (`TreeExplainer` dla płytkich drzew XGBoost vs `TreeExplainer` dla głębokich drzew Random Forest vs `KernelExplainer` dla sieci MLP) dla rosnących rozmiarów próbek $N \in \{10, 50, 100, 250, 1000\}$.
* **Wynik eksperymentu**: Empiryczne uzasadnienie doboru rozmiaru próbki badawczej w globalnym XAI oraz konieczności odseparowania modułu XAI od ścieżki krytycznej detekcji IDS.

### Skrypt 05 (`05_xai_metrics_and_feature_selection.py`)
* **Cel eksperymentu**: Ilościowa ocena jakości wyjaśnień XAI pod kątem **spójności** (Jaccard Top-$K$, korelacja rang Spearmana), **stabilności** (powtarzalność względem ziarna losowości i perturbacji $\mathcal{N}(0, 0.01\sigma)$) i **wierności** ($R^2$ lokalnego surogatu LIME oraz test *Feature Deletion*), a także ocena wpływu **selekcji cech opartej na SHAP (Top-$K$)** na skuteczność detekcji (`F1`, macierze pomyłek) i czas treningu.
* **Wynik eksperymentu**: Wykazanie, że redukcja przestrzeni cech ze 191 do Top-20/Top-30 wg $|\text{SHAP}|$ zachowuje pełną skuteczność detekcji przy znacznej redukcji czasu treningu, oraz ilościowe porównanie wierności i stabilności SHAP względem LIME.

---

## Seria 10–13: Zbiór CIC-DDoS2019

### Skrypt 10 (`10_prepare_cic_dataset.py`)
* **Cel eksperymentu**: Strumieniowe losowanie 1% wierszy z plików źródłowych zbioru CIC-DDoS2019 (~20 GB) do reprezentatywnego pliku badawczego `sampled_dataset.csv`.

### Skrypt 11 (`11_baseline_and_global_xai.py`)
* **Cel eksperymentu**: Trening modeli (**XGBoost**, **Random Forest**, **MLP**) na zbiorze CIC-DDoS2019 po usunięciu cech zdradzających etykietę (`Flow ID`, IP/Porty, `Inbound`, `Fwd Header Length.1`), weryfikacja macierzami pomyłek oraz globalna analiza SHAP dla wszystkich trzech modeli.

### Skrypt 12 (`12_local_xai_comparison.py`)
* **Cel eksperymentu**: Trening i weryfikacja macierzami pomyłek modeli (**XGBoost**, **Random Forest**, **MLP**) na zbiorze CIC-DDoS2019 oraz lokalne wyjaśnienia SHAP Waterfall i LIME dla obserwacji `instance_idx = 13`.

### Skrypt 13 (`13_kfold_statistical_evaluation.py`)
* **Cel eksperymentu**: 5-krotna stratyfikowana walidacja krzyżowa (`StratifiedKFold`) na zbiorze CIC-DDoS2019 dla modeli **XGBoost**, **Random Forest** i **MLP** wraz z sumarycznymi macierzami pomyłek (*Out-of-Fold*), analizą niezrównoważenia klas oraz testem statystycznym t-Studenta.

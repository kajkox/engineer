# Wyjaśnialność modeli uczenia maszynowego w systemach wykrywania incydentów (XAI-IDS)

Repozytorium z kodem źródłowym do pracy dyplomowej inżynierskiej realizowanej na Wydziale Informatyki i Telekomunikacji Politechniki Wrocławskiej (kierunek: Cyberbezpieczeństwo).

Projekt obejmuje implementację modułowego potoku detekcji incydentów sieciowych oraz generowania wyjaśnień globalnych i lokalnych dla trzech klasyfikatorów:
- **XGBoost** (`xgboost.XGBClassifier`),
- **Random Forest** (`sklearn.ensemble.RandomForestClassifier`),
- **MLP** (`sklearn.neural_network.MLPClassifier`),

z wykorzystaniem metod **SHAP** (`TreeExplainer`, `KernelExplainer`) oraz **LIME** (`LimeTabularExplainer`). Eksperymenty przeprowadzono na dwóch publicznych zbiorach ruchu sieciowego: **UNSW-NB15** oraz **CIC-DDoS2019**.

W repozytorium znajduje się również własny podsystem pomiarowo-profilujący (`source/measurement`), służący do rejestracji czasu wykonania poszczególnych sekcji kodu oraz zużycia zasobów sprzętowych (CPU, RAM, GPU, operacje dyskowe I/O) w całym drzewie procesów eksperymentu.

## Struktura repozytorium

```text
engineer/
├── datasets/               # Pliki CSV ze zbiorami danych (ignorowane przez Git ze względu na rozmiar)
├── figures/                # Wykresy i schematy wykorzystane w treści pracy
├── results/
│   └── measurements/       # Raporty z profilowania skryptów oraz zbiorcza tabela comparison.md / .csv
└── source/
    ├── 01..05_*.py         # Eksperymenty na zbiorze UNSW-NB15
    ├── 10..13_*.py         # Przygotowanie próbki i eksperymenty na zbiorze CIC-DDoS2019
    ├── measure.py          # Narzędzie CLI do uruchamiania skryptów pod nadzorem profilera
    └── measurement/        # Pakiet pomiarowy (czas, drzewo procesów PID, sekcje kodu, zasoby)
```

Szczegółowy opis poszczególnych skryptów znajduje się w pliku [`source/README.md`](source/README.md), natomiast opis działania i opcji profilera w [`source/measurement/README.md`](source/measurement/README.md).

## Wymagania i instalacja

Skrypty testowano w środowisku **Python 3.12**. Wymagane biblioteki można zainstalować jednym poleceniem:

```bash
pip install numpy pandas scikit-learn xgboost shap lime matplotlib scipy psutil
```

## Przygotowanie danych

Ze względu na objętość plików źródłowych katalog `datasets/` nie jest śledzony w repozytorium. Przed uruchomieniem eksperymentów należy umieścić w nim:

1. **Zbiór UNSW-NB15** ([Kaggle / UNSW Canberra](https://www.kaggle.com/datasets/ucimachinelearning/unsw-nb15-dataset)):
   - `datasets/UNSW_NB15_training-set.csv`
   - `datasets/UNSW_NB15_testing-set.csv`

2. **Zbiór CIC-DDoS2019** ([Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ddos-2019.html)):
   - Wypakuj surowe pliki CSV poszczególnych ataków (np. `DrDoS_DNS.csv`, `DrDoS_SNMP.csv`, `TFTP.csv`, `Syn.csv`, `UDPLag.csv` itd.) do katalogu `datasets/`, a następnie wygeneruj 1-procentową próbkę strumieniową (`datasets/sampled_dataset.csv`):
     ```bash
     python source/10_prepare_cic_dataset.py
     ```

## Uruchamianie eksperymentów

Każdy skrypt można uruchomić bezpośrednio:

```bash
python source/01_baseline_and_global_xai.py
python source/02_local_xai_comparison.py
```

Aby uruchomić wybrany eksperyment wraz z pełnym profilowaniem czasu i zasobów (oraz automatycznym przełączeniem `matplotlib` w tryb nieblokujący bez okien `plt.show()`), użyj skryptu `source/measure.py`:

```bash
# Pojedynczy eksperyment (po dwucyfrowym prefiksie lub ścieżce):
python source/measure.py 01
python source/measure.py 05

# Wszystkie eksperymenty badawcze (każdy w osobnym procesie + aktualizacja comparison.md):
python source/measure.py --all

# Odświeżenie samej tabeli porównawczej na podstawie zapisanych wyników:
python source/measure.py --compare
```

## Zestawienie skryptów badawczych

| Skrypt | Zbiór danych | Zakres eksperymentu |
| :--- | :--- | :--- |
| `01_baseline_and_global_xai.py` | UNSW-NB15 | Trening modeli bazowych na pełnym zestawie cech (194 po OHE), macierze pomyłek i globalne wykresy SHAP ujawniające artefakt cech TTL (`sttl`, `dttl`, `ct_state_ttl`). |
| `02_local_xai_comparison.py` | UNSW-NB15 | Ponowny trening po usunięciu cech TTL (191 cech), macierze pomyłek oraz porównanie lokalnych wyjaśnień SHAP (`waterfall`) i LIME dla pojedynczego przepływu (`idx = 65834`). |
| `03_kfold_statistical_evaluation.py` | UNSW-NB15 | 5-krotna stratyfikowana walidacja krzyżowa na połączonym zbiorze (257 673 rekordy), sumaryczne macierze pomyłek (*out-of-fold*) i test t-Studenta dla prób zależnych. |
| `04_xai_scalability_benchmark.py` | UNSW-NB15 | Pomiar czasu wyznaczania wyjaśnień `TreeExplainer` (XGBoost, RF) oraz `KernelExplainer` (MLP) w funkcji rozmiaru próbki `N = 10, 50, 100, 250, 1000`. |
| `05_xai_metrics_and_feature_selection.py` | UNSW-NB15 | Selekcja cech Top-K wg walidacyjnego rankingu SHAP względem losowego doboru cech oraz ilościowa ocena spójności (Jaccard, Spearman), stabilności i wierności (`R^2`, Feature Deletion Test). |
| `10_prepare_cic_dataset.py` | CIC-DDoS2019 | Strumieniowe losowanie 1% wierszy z surowych plików CSV (~20 GB) do pliku `datasets/sampled_dataset.csv` przy stałym ziarnie generatora (`seed = 18`). |
| `11_baseline_and_global_xai.py` | CIC-DDoS2019 | Oczyszczenie metadanych sesji i wartości `+/-inf`, trening trzech klasyfikatorów, macierze pomyłek oraz globalne wykresy SHAP. |
| `12_local_xai_comparison.py` | CIC-DDoS2019 | Weryfikacja modeli na podziale testowym oraz zestawienie lokalnych wyjaśnień SHAP i LIME dla pojedynczego przepływu ataku UDP (`idx = 13`). |
| `13_kfold_statistical_evaluation.py` | CIC-DDoS2019 | 5-krotna stratyfikowana walidacja krzyżowa na pełnej próbce (501 699 rekordów), analiza klasy mniejszościowej `BENIGN`, macierze pomyłek i test t-Studenta. |

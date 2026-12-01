# Opis skryptów w katalogu `source/`

W tym katalogu znajdują się wszystkie skrypty eksperymentalne podzielone na dwie serie (numery `01-05` dotyczą zbioru **UNSW-NB15**, a numery `10-13` zbioru **CIC-DDoS2019**) oraz narzędzie `measure.py` wraz z pakietem `measurement/`.

Wszystkie skrypty korzystają ze ścieżek względnych względem katalogu głównego repozytorium (`../datasets/` dla danych wejściowych oraz `../figures/` dla zapisywanych wykresów) i stałego ziarna losowości (`random_state = 18`), dzięki czemu wyniki klasyfikacji i wyjaśnień są powtarzalne między uruchomieniami.

---

## Seria 01-05: UNSW-NB15

### `01_baseline_and_global_xai.py`
Trening bazowych wersji XGBoost, Random Forest oraz MLP na fabrycznym podziale zbioru UNSW-NB15 bez usuwania cech związanych z czasem życia pakietu (`TTL`). Po kodowaniu One-Hot Encoding zbiór liczy 194 cechy. Skrypt wypisuje raporty klasyfikacji, zapisuje macierze pomyłek (`confusion_matrix_01_*.png`) i generuje globalne wykresy `shap.summary_plot` (`shap_global_01_*.png`) pokazujące dominację cech `sttl`, `ct_state_ttl` oraz `dttl`.

Dla modeli drzewiastych (`TreeExplainer`) używana jest próbka `N = 1000` rekordów testowych, natomiast dla sieci MLP (`KernelExplainer`) domyślnie `N = 100`. Ustawienie zmiennej środowiskowej `MLP_FULL_1000=1` wymusza dodatkowy przebieg `KernelExplainer` na `N = 1000` próbkach.

### `02_local_xai_comparison.py`
Usuwa ze zbioru artefakty laboratoryjne `sttl`, `dttl` i `ct_state_ttl` (pozostaje 191 cech), ponownie trenuje wszystkie trzy klasyfikatory i zapisuje macierze pomyłek (`confusion_matrix_02_*.png`). W drugiej części generuje lokalne wyjaśnienia dla wybranej obserwacji ataku ze zbioru testowego (`instance_idx = 65834`) za pomocą wykresów kaskadowych SHAP (`shap_waterfall_02_*.png`) oraz lokalnego modelu liniowego LIME (`lime_explanation_02_*.png`).

### `03_kfold_statistical_evaluation.py`
Łączy podzbiór treningowy i testowy UNSW-NB15 (łącznie 257 673 obserwacje po odrzuceniu cech TTL) i przeprowadza 5-krotną stratyfikowaną walidację krzyżową (`StratifiedKFold`). Zbiera wyniki miary `F1` dla każdego foldu, buduje sumaryczne macierze pomyłek *out-of-fold* (`confusion_matrix_03_kfold_unsw.png`) oraz wykonuje test t-Studenta dla prób zależnych (`scipy.stats.ttest_rel`) pomiędzy Random Forest a XGBoost.

### `04_xai_scalability_benchmark.py`
Mierzy czas generowania wyjaśnień SHAP dla rosnących rozmiarów próbki testowej (`N = 10, 50, 100, 250, 1000`) dla kombinacji:
- XGBoost + `TreeExplainer` (płytkie drzewa `max_depth = 6`),
- Random Forest + `TreeExplainer` (głębokie, nieprzycinane drzewa losowe),
- MLP + `KernelExplainer` (`kmeans` na 20 centroidach tła, `nsamples = 100`).

Zapisuje surowe pomiary do `xai_scalability_results.csv` oraz wykres w skali liniowej i logarytmicznej do `xai_scalability_comparison.png`.

### `05_xai_metrics_and_feature_selection.py`
Skrypt łączy badanie redukcji wymiarowości z ilościową weryfikacją jakości wyjaśnień:
1. **Selekcja cech wg SHAP** - dzieli zbiór treningowy w proporcji `80% / 20%`, uczy pomocniczy model na części uczącej i wyznacza globalny ranking `|SHAP|` na rozłącznym podzbiorze walidacyjnym (`35 069` rekordów, bez udziału zbioru testowego). Następnie porównuje skuteczność (`F1`, precyzja, czułość, macierze pomyłek i czas uczenia) modeli trenowanych na `Top-K` cechach (`K = 5, 10, 20, 30, 50, 191`) z losowym doborem `K` cech uśrednionym po 5 losowaniach (`shap_feature_selection_results.csv`, `shap_feature_selection_curve.png`, `confusion_matrix_05_top20_shap_unsw.png`).
2. **Spójność wyjaśnień** - na losowej próbie 15 ataków liczy indeks podobieństwa Jaccarda (`Top-5`, `Top-10`) oraz korelację rang Spearmana między bezwzględnymi wagami SHAP i LIME, a także współczynnik determinacji `R^2` lokalnego surogatu LIME (`xai_consistency_results.csv`).
3. **Stabilność wyjaśnień** - bada powtarzalność wyjaśnień przy zmianie ziarna generatora losowego oraz odporność na szum gaussowski `N(0, 0.01 * sigma)` dodawany do cech ciągłych w `R = 10` powtórzeniach (`xai_stability_results.csv`).
4. **Wierność wyjaśnień (Feature Deletion Test)** - mierzy spadek średniego prawdopodobieństwa `P(Attack)` po zastąpieniu `k = 1, 3, 5, 10` najważniejszych cech wg SHAP i LIME medianą ruchu normalnego względem losowego maskowania cech (`xai_faithfulness_deletion_results.csv`, `xai_faithfulness_and_stability.png`).

---

## Seria 10-13: CIC-DDoS2019

### `10_prepare_cic_dataset.py`
Przetwarza surowe pliki CSV zbioru CIC-DDoS2019 z katalogu `datasets/`, losując w locie 1% rekordów na etapie odczytu (`skiprows` w `pandas.read_csv`) przy ziarnie `seed = 18`. Wynik zapisywany jest do pliku `datasets/sampled_dataset.csv` (`501 699` wierszy). Skrypt automatycznie pomija pliki zbioru UNSW-NB15 oraz wcześniejszy plik `sampled_dataset.csv`, jeśli znajdują się w tym samym folderze.

### `11_baseline_and_global_xai.py`
Wczytuje `sampled_dataset.csv`, odrzuca 10 kolumn identyfikujących sesję i topologię laboratoryjną (`Flow ID`, adresy IP, porty, `Timestamp`, `SimillarHTTP`, `Inbound`, duplikat `Fwd Header Length.1`), zamienia wartości `+/-inf` wynikające z dzielenia przez zero oraz dzieli dane stratyfikowanie w proporcji `80% / 20%`. Trenuje XGBoost, Random Forest i MLP, zapisuje macierze pomyłek (`confusion_matrix_11_*.png`) oraz globalne wykresy SHAP (`shap_global_11_*.png`).

### `12_local_xai_comparison.py`
Analogiczny potok przygotowania danych i weryfikacji macierzami pomyłek na zbiorze CIC-DDoS2019, uzupełniony o analizę lokalną pojedynczego przepływu ataku DDoS w protokole UDP (`instance_idx = 13`). Generuje wykresy kaskadowe SHAP (`shap_waterfall_12_*.png`) oraz wykresy wag lokalnych LIME (`lime_explanation_12_*.png`) dla wszystkich trzech klasyfikatorów.

### `13_kfold_statistical_evaluation.py`
Przeprowadza 5-krotną stratyfikowaną walidację krzyżową na całym podzbiorze CIC-DDoS2019 (`501 699` rekordów: `557` obserwacji klasy `BENIGN` i `501 142` obserwacje klasy `Attack`), zapisuje sumaryczne macierze pomyłek *out-of-fold* (`confusion_matrix_13_kfold_cic.png`), wykonuje test t-Studenta dla prób zależnych i wypisuje szczegółowy rozkład podkategorii ataków w zbiorze.

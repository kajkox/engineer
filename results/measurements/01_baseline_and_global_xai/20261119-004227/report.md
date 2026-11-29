# Raport pomiaru: `01_baseline_and_global_xai`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\01_baseline_and_global_xai.py`
- **Start / koniec:** 2026-11-19T00:42:27+01:00 → 2026-11-19T00:51:22+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `77d6b8d99fdfc42d…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 8 min 53.3 s |
| Czas CPU — proces główny (wszystkie wątki) | 10 min 10.6 s |
| Czas CPU — drzewo procesów (z próbkowania) | 10 min 11.5 s |
| Średnio wykorzystane rdzenie | 1.15 |
| Średnie CPU procesu (% jednego rdzenia) | 115% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 7.2% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1501% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1024 MiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.02 GiB |
| Średni RAM drzewa procesów | 908 MiB |
| Szczytowy RAM zajęty w systemie | 12.44 GiB |
| Odczyt / zapis dysku (I/O) | 218 MiB / 2 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 2134 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 8.2%, RAM systemu 10.77 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `25472` | główny (eksperyment) | `python.exe` | 8 min 53.3 s (100.0%) | 610.56 | 1.14 | 114% / 1501% | 908 MiB / 1024 MiB | — | 71 | 217 MiB / 2 MiB |
| `22664` | potomny (worker) | `powershell.exe` | 1.50 s (0.3%) | 0.94 | 0.62 | 63% / 163% | 89 MiB / 104 MiB | — | 32 | 1 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–12 | 10.91 s | 2.0% | 1 | 3.12 | 0.29 | 175 MiB | 28% | — |
| 1 | Konfiguracja rozmiaru próbki SHAP: | 13–21 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 2 | 1. Wczytanie pełnych danych UNSW-NB15 (bez usuwania sttl!) | 22–31 | 1.25 s | 0.2% | 1 | 1.02 | 0.81 | 271 MiB | 76% | — |
| 3 | 2. Preprocesing (One-Hot Encoding + Standaryzacja dla MLP) | 32–49 | 703 ms | 0.1% | 1 | 0.70 | 1.00 | 883 MiB | 100% | — |
| 4 | 3a. Trening modelu bazowego - XGBoost | 50–54 | 1.84 s | 0.3% | 1 | 24.39 | 13.24 | 741 MiB | 1250% | — |
| 5 | 3b. Trening modelu bazowego - Random Forest | 55–58 | 3.18 s | 0.6% | 1 | 39.16 | 12.31 | 972 MiB | 1279% | — |
| 6 | 3c. Trening modelu bazowego - MLP (Sieć neuronowa) | 59–62 | 28.36 s | 5.3% | 1 | 40.28 | 1.42 | 870 MiB | 142% | — |
| 7 | 4. Weryfikacja modeli - Macierze pomyłek (XGBoost, Random Forest, MLP) | 63–82 | 405 ms | 0.1% | 4 | 2.64 | 6.52 | 802 MiB | 181% | — |
| 8 | Zapis pojedynczej macierzy pomyłek | 83–91 | 934 ms | 0.2% | 3 | 1.58 | 1.69 | 823 MiB | 367% | — |
| 9 | Rysowanie na wspólnym wykresie 1x3 | 92–101 | 714 ms | 0.1% | 4 | 0.70 | 0.98 | 895 MiB | 100% | — |
| 10 | Przygotowanie próbek do globalnego SHAP (z tym samym ziarnem losowości) | 102–105 | 12 ms | 0.0% | 1 | 0.02 | 1.29 | — | — | — |
| 11 | 5a. Generowanie globalnego SHAP - XGBoost (TreeExplainer, N=1000) | 106–121 | 2.86 s | 0.5% | 1 | 5.23 | 1.83 | 923 MiB | 186% | — |
| 12 | 5b. Generowanie globalnego SHAP - Random Forest (TreeExplainer, N=1000) | 122–142 | 7 min 56.1 s | 89.3% | 1 | 472.66 | 0.99 | 1009 MiB | 99% | — |
| 13 | 5c. Generowanie globalnego SHAP - MLP (KernelExplainer, próbka zoptymalizowana… | 143–158 | 6.07 s | 1.1% | 1 | 19.06 | 3.14 | 1.02 GiB | 323% | — |
| 14 | 5d. Analiza wydajności SHAP (Uzasadnienie mniejszej próbki dla MLP w pracy inży… | 159–186 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | 951 MiB | 61% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 01_baseline_and_global_xai.py:126 | `shap_values_rf_raw = explainer_rf.shap_values(X_sample_tree, check_add` | 7 min 54.9 s | 89.0% | 1 | 932 MiB | 99% |
| 01_baseline_and_global_xai.py:61 | `mlp_model.fit(X_train_mlp, y_train)` | 28.36 s | 5.3% | 1 | 870 MiB | 142% |
| 01_baseline_and_global_xai.py:5 | `import xgboost as xgb` | 6.91 s | 1.3% | 1 | 155 MiB | 27% |
| 01_baseline_and_global_xai.py:57 | `rf_model.fit(X_train_encoded, y_train)` | 3.18 s | 0.6% | 1 | 972 MiB | 1279% |
| 01_baseline_and_global_xai.py:146 | `bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)),` | 3.08 s | 0.6% | 1 | 1.02 GiB | 485% |
| 01_baseline_and_global_xai.py:3 | `import pandas as pd` | 2.16 s | 0.4% | 1 | 87 MiB | 26% |
| 01_baseline_and_global_xai.py:147 | `explainer_mlp = shap.KernelExplainer(lambda x: mlp_model.predict_proba` | 2.15 s | 0.4% | 201 | 948 MiB | 171% |
| 01_baseline_and_global_xai.py:53 | `xgb_model.fit(X_train_encoded, y_train)` | 1.84 s | 0.3% | 1 | 741 MiB | 1250% |
| 01_baseline_and_global_xai.py:6 | `import shap` | 1.83 s | 0.3% | 1 | 175 MiB | 33% |
| 01_baseline_and_global_xai.py:118 | `plt.savefig("shap_global_01_xgb.png", bbox_inches='tight', dpi=300)` | 1.59 s | 0.3% | 1 | 923 MiB | 97% |
| 01_baseline_and_global_xai.py:117 | `plt.savefig("shap_global.png", bbox_inches='tight', dpi=300)` | 959 ms | 0.2% | 1 | 923 MiB | 98% |
| 01_baseline_and_global_xai.py:23 | `train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\` | 917 ms | 0.2% | 1 | 249 MiB | 75% |
| 01_baseline_and_global_xai.py:139 | `plt.savefig("shap_global_01_rf.png", bbox_inches='tight', dpi=300)` | 914 ms | 0.2% | 1 | 1009 MiB | 100% |
| 01_baseline_and_global_xai.py:89 | `fig_single.savefig(cm_file, bbox_inches='tight', dpi=300)` | 751 ms | 0.1% | 3 | 823 MiB | 367% |
| 01_baseline_and_global_xai.py:98 | `fig_all.savefig("confusion_matrix_01_baseline_unsw.png", bbox_inches='` | 677 ms | 0.1% | 1 | 895 MiB | 100% |

## Zasoby w czasie

![Zasoby w czasie](resources.png)

## Środowisko

| | |
|---|---|
| Komputer | LaptopKaj |
| System | Windows 11 (10.0.26200) |
| CPU | AMD Ryzen 7 5825U with Radeon Graphics — 8 rdz. fiz. / 16 log. |
| RAM | 15.35 GiB |
| Karty graficzne | AMD Radeon (TM) Graphics |
| Backend GPU | none |
| Python | 3.12.6 |

**Pakiety użyte przez eksperyment:** cffi 1.17.1, charset-normalizer 3.3.2, cloudpickle 3.1.2, colorama 0.4.6, cycler 0.12.1, joblib 1.5.3, kiwisolver 1.4.9, lime 0.2.0.1, matplotlib 3.10.8, numpy 2.5.4, packaging 26.3, pandas 3.0.3, pillow 10.2.0, protobuf 3.10.0, psutil 5.9.7, pyparsing 3.2.3, python-dateutil 2.9.0.post0, pytz 2024.1, scikit-learn 1.8.0, scipy 1.17.1, shap 0.54.1, six 1.17.0, slicer 0.0.8, threadpoolctl 3.6.0, tqdm 4.70.1, xgboost 3.4.1

## Metodyka i uwagi

- Próbkowanie zasobów co 0.25 s (process: osobny proces — niezależny od GIL, nie obciąża eksperymentu). RAM/CPU obejmują proces eksperymentu i wszystkie jego procesy potomne.
- Czas sekcji/linii mierzony dokładnie (zdarzenia wykonania linii, backend `monitoring`); czas spędzony w bibliotekach przypisywany jest linii skryptu, która je wywołała.
- Szczyt RAM w sekcji uwzględnia high-water mark procesu, więc krótkie skoki pamięci między próbkami nie są gubione. Średnie CPU/GPU w sekcjach krótszych niż interwał mogą być niedostępne (—).
- Pomiar GPU niedostępny: nvml: nie znaleziono biblioteki NVML (Could not find module 'nvml.dll' (or one of its dependencies). Try using the full path with constructor syntax.); pdh: liczniki PDH GPU niedostępne w tym środowisku.

## Pliki

- `summary.json` — pełne wyniki (do dalszej analizy)
- `report.md` — raport czytelny dla człowieka
- `processes.csv` — czas i zasoby w podziale na procesy systemowe (PID)
- `sections.csv` — czas i zasoby per sekcja kodu
- `lines.csv` — najbardziej czasochłonne linie
- `timeseries.csv` — przebieg zasobów w czasie (każda próbka)
- `resources.png` — wykres zasobów w czasie z podziałem na sekcje

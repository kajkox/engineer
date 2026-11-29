# Raport pomiaru: `03_kfold_statistical_evaluation`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\03_kfold_statistical_evaluation.py`
- **Start / koniec:** 2026-11-19T00:51:29+01:00 → 2026-11-19T00:55:09+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `da763f86cb4c2b58…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 3 min 38.7 s |
| Czas CPU — proces główny (wszystkie wątki) | 10 min 53.3 s |
| Czas CPU — drzewo procesów (z próbkowania) | 10 min 53.3 s |
| Średnio wykorzystane rdzenie | 2.99 |
| Średnie CPU procesu (% jednego rdzenia) | 298% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 18.6% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1505% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.53 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.53 GiB |
| Średni RAM drzewa procesów | 1.17 GiB |
| Szczytowy RAM zajęty w systemie | 12.76 GiB |
| Odczyt / zapis dysku (I/O) | 94 MiB / 0 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 876 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 13.2%, RAM systemu 11.17 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `31872` | główny (eksperyment) | `python.exe` | 3 min 38.7 s (100.0%) | 653.30 | 2.99 | 298% / 1505% | 1.17 GiB / 1.53 GiB | — | 71 | 94 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–12 | 3.12 s | 1.4% | 1 | 2.22 | 0.71 | 161 MiB | 70% | — |
| 1 | 1. Ładowanie i łączenie danych pod K-Fold (bez sttl) | 13–28 | 1.18 s | 0.5% | 1 | 1.16 | 0.98 | 418 MiB | 96% | — |
| 2 | 2. Inicjalizacja K-Fold | 29–40 | 580 ms | 0.3% | 6 | 0.55 | 0.94 | 1.18 GiB | 240% | — |
| 3 | XGBoost | 41–50 | 10.17 s | 4.7% | 5 | 137.41 | 13.51 | 1.14 GiB | 1270% | — |
| 4 | Random Forest | 51–59 | 22.39 s | 10.2% | 5 | 263.16 | 11.76 | 1.34 GiB | 1205% | — |
| 5 | MLP (Multi-Layer Perceptron) | 60–73 | 3 min 00.5 s | 82.5% | 5 | 248.05 | 1.37 | 1.53 GiB | 138% | — |
| 6 | ZMODYFIKOWANO PRINT: MLP + Macierze pomyłek per fold | 74–77 | 0 ms | 0.0% | 5 | 0.00 | 0.00 | — | — | — |
| 7 | 3. Podsumowanie i Analiza Statystyczna | 78–83 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 8 | 4. Sumaryczne Macierze Pomyłek (Out-of-Fold z 5 foldów) | 84–102 | 786 ms | 0.4% | 1 | 0.77 | 0.97 | 1.11 GiB | 120% | — |
| 9 | Test T-Studenta dla prób zależnych (Zostawiamy główne porównanie RF vs XGB) | 103–110 | 3 ms | 0.0% | 1 | 0.00 | 0.00 | 1.04 GiB | 30% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 03_kfold_statistical_evaluation.py:66 | `mlp_model.fit(X_tr_mlp, y_tr)` | 2 min 56.8 s | 80.8% | 5 | 1.21 GiB | 138% |
| 03_kfold_statistical_evaluation.py:53 | `rf_model.fit(X_tr, y_tr)` | 21.67 s | 9.9% | 5 | 1.34 GiB | 1225% |
| 03_kfold_statistical_evaluation.py:44 | `xgb_model.fit(X_tr, y_tr)` | 9.74 s | 4.5% | 5 | 1.14 GiB | 1268% |
| 03_kfold_statistical_evaluation.py:62 | `X_tr_mlp = scaler.fit_transform(X_tr.fillna(0))` | 3.33 s | 1.5% | 5 | 1.53 GiB | 180% |
| 03_kfold_statistical_evaluation.py:4 | `import xgboost as xgb` | 2.07 s | 0.9% | 1 | 149 MiB | 80% |
| 03_kfold_statistical_evaluation.py:2 | `import pandas as pd` | 832 ms | 0.4% | 1 | 87 MiB | 40% |
| 03_kfold_statistical_evaluation.py:99 | `plt.savefig("confusion_matrix_03_kfold_unsw.png", bbox_inches='tight',` | 718 ms | 0.3% | 1 | 1.11 GiB | 98% |
| 03_kfold_statistical_evaluation.py:20 | `train_df = pd.read_csv(train_path)` | 705 ms | 0.3% | 1 | 239 MiB | 94% |
| 03_kfold_statistical_evaluation.py:54 | `rf_pred = rf_model.predict(X_te)` | 547 ms | 0.3% | 5 | 1.09 GiB | 244% |
| 03_kfold_statistical_evaluation.py:38 | `X_tr, X_te = X_full.iloc[train_idx], X_full.iloc[test_idx]` | 535 ms | 0.2% | 5 | 1.18 GiB | 240% |
| 03_kfold_statistical_evaluation.py:21 | `test_df = pd.read_csv(test_path)` | 294 ms | 0.1% | 1 | 260 MiB | 100% |
| 03_kfold_statistical_evaluation.py:63 | `X_te_mlp = scaler.transform(X_te.fillna(0))` | 216 ms | 0.1% | 5 | 1.06 GiB | 94% |
| 03_kfold_statistical_evaluation.py:45 | `xgb_pred = xgb_model.predict(X_te)` | 210 ms | 0.1% | 5 | 1.05 GiB | 1372% |
| 03_kfold_statistical_evaluation.py:6 | `from sklearn.ensemble import RandomForestClassifier` | 206 ms | 0.1% | 1 | 161 MiB | 81% |
| 03_kfold_statistical_evaluation.py:46 | `xgb_rep = classification_report(y_te, xgb_pred, output_dict=True)` | 175 ms | 0.1% | 5 | — | — |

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

**Pakiety użyte przez eksperyment:** cffi 1.17.1, charset-normalizer 3.3.2, cycler 0.12.1, joblib 1.5.3, kiwisolver 1.4.9, matplotlib 3.10.8, numpy 2.5.4, packaging 26.3, pandas 3.0.3, pillow 10.2.0, protobuf 3.10.0, psutil 5.9.7, pyparsing 3.2.3, python-dateutil 2.9.0.post0, pytz 2024.1, scikit-learn 1.8.0, scipy 1.17.1, six 1.17.0, threadpoolctl 3.6.0, xgboost 3.4.1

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

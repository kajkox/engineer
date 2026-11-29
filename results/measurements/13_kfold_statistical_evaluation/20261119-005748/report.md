# Raport pomiaru: `13_kfold_statistical_evaluation`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\13_kfold_statistical_evaluation.py`
- **Start / koniec:** 2026-11-19T00:57:48+01:00 → 2026-11-19T00:59:49+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `b6cbf92743f01e37…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 1 min 59.7 s |
| Czas CPU — proces główny (wszystkie wątki) | 7 min 12.3 s |
| Czas CPU — drzewo procesów (z próbkowania) | 7 min 12.3 s |
| Średnio wykorzystane rdzenie | 3.61 |
| Średnie CPU procesu (% jednego rdzenia) | 361% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 22.6% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1513% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.46 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.46 GiB |
| Średni RAM drzewa procesów | 1.15 GiB |
| Szczytowy RAM zajęty w systemie | 12.70 GiB |
| Odczyt / zapis dysku (I/O) | 263 MiB / 0 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 479 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 12.3%, RAM systemu 11.28 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `29880` | główny (eksperyment) | `python.exe` | 1 min 59.7 s (100.0%) | 432.30 | 3.61 | 361% / 1513% | 1.15 GiB / 1.46 GiB | — | 71 | 263 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–11 | 3.40 s | 2.8% | 1 | 2.58 | 0.76 | 160 MiB | 76% | — |
| 1 | 1. Ładowanie i preprocesing danych CIC-DDoS2019 pod K-Fold | 12–20 | 6.83 s | 5.7% | 1 | 6.78 | 0.99 | 1.44 GiB | 98% | — |
| 2 | Ekstrakcja i binarizacja etykiet (Tekst -> 0/1). | 21–24 | 198 ms | 0.2% | 1 | 0.20 | 1.03 | 1.44 GiB | 100% | — |
| 3 | Oddzielenie cech i usunięcie zanieczyszczeń oraz samej etykiety | 25–27 | 1 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 4 | One-Hot Encoding dla zmiennych kategorycznych | 28–30 | 66 ms | 0.1% | 1 | 0.06 | 0.95 | 718 MiB | 100% | — |
| 5 | KRYTYCZNE DLA CIC-DDoS2019: Zamiana dzielenia przez zero (inf) na brak danych (… | 31–33 | 93 ms | 0.1% | 1 | 0.09 | 1.01 | — | — | — |
| 6 | 2. Inicjalizacja K-Fold | 34–45 | 521 ms | 0.4% | 6 | 0.53 | 1.02 | 1.21 GiB | 203% | — |
| 7 | XGBoost | 46–55 | 15.32 s | 12.8% | 5 | 189.64 | 12.38 | 1.24 GiB | 1185% | — |
| 8 | Random Forest | 56–64 | 14.86 s | 12.4% | 5 | 147.16 | 9.91 | 1.46 GiB | 1040% | — |
| 9 | DODANO: MLP | 65–79 | 1 min 17.5 s | 64.8% | 5 | 84.38 | 1.09 | 1.45 GiB | 108% | — |
| 10 | ZMODYFIKOWANO PRINT: MLP + Macierze pomyłek per fold | 80–83 | 0 ms | 0.0% | 5 | 0.00 | 0.00 | — | — | — |
| 11 | 3. Podsumowanie i Analiza Statystyczna | 84–89 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 12 | 4. Sumaryczne Macierze Pomyłek (Out-of-Fold z 5 foldów) | 90–108 | 847 ms | 0.7% | 1 | 0.83 | 0.98 | 1.15 GiB | 98% | — |
| 13 | Test T-Studenta dla prób zależnych | 109–119 | 41 ms | 0.0% | 1 | 0.05 | 1.15 | 1.08 GiB | 92% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 13_kfold_statistical_evaluation.py:72 | `mlp_model.fit(X_tr_mlp, y_tr)` | 1 min 14.1 s | 62.0% | 5 | 1.20 GiB | 107% |
| 13_kfold_statistical_evaluation.py:49 | `xgb_model.fit(X_tr, y_tr)` | 14.75 s | 12.3% | 5 | 1.24 GiB | 1177% |
| 13_kfold_statistical_evaluation.py:58 | `rf_model.fit(X_tr, y_tr)` | 14.24 s | 11.9% | 5 | 1.46 GiB | 1054% |
| 13_kfold_statistical_evaluation.py:13 | `full_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\` | 6.83 s | 5.7% | 1 | 1.44 GiB | 98% |
| 13_kfold_statistical_evaluation.py:68 | `X_tr_mlp = scaler.fit_transform(X_tr.fillna(0))` | 2.68 s | 2.2% | 5 | 1.45 GiB | 122% |
| 13_kfold_statistical_evaluation.py:3 | `import xgboost as xgb` | 2.26 s | 1.9% | 1 | 149 MiB | 83% |
| 13_kfold_statistical_evaluation.py:1 | `import pandas as pd` | 903 ms | 0.8% | 1 | 85 MiB | 54% |
| 13_kfold_statistical_evaluation.py:105 | `plt.savefig("confusion_matrix_13_kfold_cic.png", bbox_inches='tight', ` | 776 ms | 0.6% | 1 | 1.15 GiB | 98% |
| 13_kfold_statistical_evaluation.py:59 | `rf_pred = rf_model.predict(X_te)` | 437 ms | 0.4% | 5 | 1.09 GiB | 638% |
| 13_kfold_statistical_evaluation.py:43 | `X_tr, X_te = X_full.iloc[train_idx], X_full.iloc[test_idx]` | 434 ms | 0.4% | 5 | 1.21 GiB | 203% |
| 13_kfold_statistical_evaluation.py:51 | `xgb_rep = classification_report(y_te, xgb_pred, output_dict=True)` | 299 ms | 0.3% | 5 | 1.07 GiB | 1402% |
| 13_kfold_statistical_evaluation.py:69 | `X_te_mlp = scaler.transform(X_te.fillna(0))` | 276 ms | 0.2% | 5 | — | — |
| 13_kfold_statistical_evaluation.py:5 | `from sklearn.ensemble import RandomForestClassifier` | 227 ms | 0.2% | 1 | 160 MiB | 81% |
| 13_kfold_statistical_evaluation.py:73 | `mlp_pred = mlp_model.predict(X_te_mlp)` | 210 ms | 0.2% | 5 | 1.09 GiB | 293% |
| 13_kfold_statistical_evaluation.py:23 | `y_full = pd.Series(np.where(y_raw.str.upper().str.contains("BENIGN"), ` | 197 ms | 0.2% | 1 | 1.44 GiB | 100% |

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

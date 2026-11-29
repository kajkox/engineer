# Raport pomiaru: `04_xai_scalability_benchmark`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\04_xai_scalability_benchmark.py`
- **Start / koniec:** 2026-11-17T18:18:06+01:00 → 2026-11-17T18:28:46+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `0015e18d1a51a25a…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 10 min 39.2 s |
| Czas CPU — proces główny (wszystkie wątki) | 11 min 55.0 s |
| Czas CPU — drzewo procesów (z próbkowania) | 11 min 55.7 s |
| Średnio wykorzystane rdzenie | 1.12 |
| Średnie CPU procesu (% jednego rdzenia) | 112% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 7.0% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1584% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 961 MiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 993 MiB |
| Średni RAM drzewa procesów | 807 MiB |
| Szczytowy RAM zajęty w systemie | 11.53 GiB |
| Odczyt / zapis dysku (I/O) | 110 MiB / 0 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 2557 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 5.3%, RAM systemu 10.52 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `30416` | główny (eksperyment) | `python.exe` | 10 min 39.2 s (100.0%) | 714.98 | 1.12 | 112% / 1584% | 807 MiB / 961 MiB | — | 71 | 109 MiB / 0 MiB |
| `25692` | potomny (worker) | `powershell.exe` | 750 ms (0.1%) | 0.69 | 0.92 | 92% / 106% | 74 MiB / 102 MiB | — | 30 | 1 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–20 | 3.02 s | 0.5% | 1 | 2.22 | 0.73 | 175 MiB | 73% | — |
| 1 | Rozmiary próbek badane w teście skalowalności | 21–23 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 2 | 1. Wczytanie i przygotowanie danych UNSW-NB15 (bez artefaktów TTL) | 24–37 | 1.43 s | 0.2% | 1 | 1.42 | 1.00 | 873 MiB | 98% | — |
| 3 | 2. Trening wszystkich trzech modeli (XGBoost, Random Forest, MLP) | 38–48 | 27.45 s | 4.3% | 1 | 85.98 | 3.13 | 961 MiB | 314% | — |
| 4 | 2b. Weryfikacja modeli - Macierze pomyłek przed testem wydajności XAI | 49–63 | 845 ms | 0.1% | 1 | 2.95 | 3.49 | 858 MiB | 314% | — |
| 5 | 3. Inicjalizacja explainerów SHAP | 64–71 | 21.22 s | 3.3% | 6 | 35.09 | 1.65 | 993 MiB | 155% | — |
| 6 | 4a. Pomiar skalowalności SHAP - XGBoost (TreeExplainer) | 72–81 | 129 ms | 0.0% | 1 | 1.94 | 15.07 | 891 MiB | 1550% | — |
| 7 | 4b. Pomiar skalowalności SHAP - Random Forest (TreeExplainer) | 82–91 | 9 min 44.4 s | 91.4% | 1 | 584.58 | 1.00 | 892 MiB | 100% | — |
| 8 | 4c. Pomiar skalowalności SHAP - MLP (KernelExplainer - degradacja wydajności dl… | 92–102 | 43 ms | 0.0% | 6 | 0.08 | 1.80 | — | — | — |
| 9 | 5. Podsumowanie wyników i wykres skalowalności czasowej | 103–144 | 714 ms | 0.1% | 1 | 0.72 | 1.01 | 878 MiB | 98% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 04_xai_scalability_benchmark.py:87 | `_ = explainer_rf.shap_values(sample_df, check_additivity=False)` | 9 min 44.3 s | 91.4% | 5 | 892 MiB | 100% |
| 04_xai_scalability_benchmark.py:47 | `mlp_model.fit(X_train_mlp, y_train)` | 23.38 s | 3.7% | 1 | 863 MiB | 131% |
| 04_xai_scalability_benchmark.py:68 | `explainer_mlp = shap.KernelExplainer(lambda x: mlp_model.predict_proba` | 19.29 s | 3.0% | 2821 | 810 MiB | 103% |
| 04_xai_scalability_benchmark.py:44 | `rf_model.fit(X_train, y_train)` | 2.91 s | 0.5% | 1 | 961 MiB | 1323% |
| 04_xai_scalability_benchmark.py:67 | `bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)),` | 1.85 s | 0.3% | 1 | 993 MiB | 728% |
| 04_xai_scalability_benchmark.py:11 | `import xgboost as xgb` | 1.66 s | 0.3% | 1 | 148 MiB | 80% |
| 04_xai_scalability_benchmark.py:41 | `xgb_model.fit(X_train, y_train)` | 1.15 s | 0.2% | 1 | 731 MiB | 1284% |
| 04_xai_scalability_benchmark.py:9 | `import pandas as pd` | 764 ms | 0.1% | 1 | 89 MiB | 52% |
| 04_xai_scalability_benchmark.py:12 | `import shap` | 592 ms | 0.1% | 1 | 175 MiB | 81% |
| 04_xai_scalability_benchmark.py:60 | `fig_cm.savefig("confusion_matrix_04_benchmark_unsw.png", bbox_inches='` | 587 ms | 0.1% | 1 | 858 MiB | 288% |
| 04_xai_scalability_benchmark.py:25 | `train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\` | 502 ms | 0.1% | 1 | 251 MiB | 94% |
| 04_xai_scalability_benchmark.py:141 | `fig_scale.savefig("xai_scalability_comparison.png", bbox_inches='tight` | 490 ms | 0.1% | 1 | 878 MiB | 100% |
| 04_xai_scalability_benchmark.py:35 | `X_train_mlp = pd.DataFrame(scaler.fit_transform(X_train.fillna(0)), co` | 471 ms | 0.1% | 1 | 873 MiB | 100% |
| 04_xai_scalability_benchmark.py:26 | `test_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\` | 236 ms | 0.0% | 1 | 279 MiB | 100% |
| 04_xai_scalability_benchmark.py:140 | `fig_scale.tight_layout()` | 193 ms | 0.0% | 1 | — | — |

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

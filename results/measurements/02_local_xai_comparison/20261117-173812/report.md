# Raport pomiaru: `02_local_xai_comparison`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\02_local_xai_comparison.py`
- **Start / koniec:** 2026-11-17T17:38:12+01:00 → 2026-11-17T17:39:50+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `31336c98d6` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `2dd6a73a324c601f…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 1 min 36.5 s |
| Czas CPU — proces główny (wszystkie wątki) | 3 min 16.1 s |
| Czas CPU — drzewo procesów (z próbkowania) | 3 min 17.6 s |
| Średnio wykorzystane rdzenie | 2.05 |
| Średnie CPU procesu (% jednego rdzenia) | 205% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 12.8% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1608% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.22 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.22 GiB |
| Średni RAM drzewa procesów | 802 MiB |
| Szczytowy RAM zajęty w systemie | 10.97 GiB |
| Odczyt / zapis dysku (I/O) | 279 MiB / 2 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 387 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 4.2%, RAM systemu 9.92 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `21104` | główny (eksperyment) | `python.exe` | 1 min 36.5 s (100.0%) | 196.06 | 2.03 | 203% / 1608% | 801 MiB / 1.22 GiB | — | 71 | 278 MiB / 2 MiB |
| `8028` | potomny (worker) | `powershell.exe` | 1.50 s (1.6%) | 1.50 | 1.00 | 100% / 194% | 69 MiB / 104 MiB | — | 33 | 1 MiB / 0 MiB |
| `27208` | potomny (worker) | `cmd.exe` | 250 ms (0.3%) | 0.02 | 0.06 | 6% / 6% | 7 MiB / 7 MiB | — | 3 | 0 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–12 | 6.95 s | 7.2% | 1 | 5.11 | 0.73 | 174 MiB | 74% | — |
| 1 | 1. Wczytanie danych UNSW-NB15 z USUNIĘCIEM artefaktów TTL ('sttl', 'dttl', 'ct_… | 13–22 | 2.00 s | 2.1% | 1 | 1.95 | 0.98 | 312 MiB | 93% | — |
| 2 | Standaryzacja dla modelu MLP (z zachowaniem nazw kolumn dla XAI) | 23–35 | 900 ms | 0.9% | 1 | 0.86 | 0.96 | 872 MiB | 98% | — |
| 3 | 2a. Trening czystego modelu - XGBoost | 36–40 | 2.27 s | 2.3% | 1 | 29.25 | 12.90 | 731 MiB | 1217% | — |
| 4 | 2b. Trening czystego modelu - Random Forest | 41–44 | 3.54 s | 3.7% | 1 | 42.98 | 12.14 | 961 MiB | 1291% | — |
| 5 | 2c. Trening czystego modelu - MLP (Sieć neuronowa) | 45–48 | 1 min 03.7 s | 65.9% | 1 | 76.42 | 1.20 | 863 MiB | 120% | — |
| 6 | 3. Weryfikacja czystych modeli - Macierze pomyłek (XGBoost, Random Forest, MLP) | 49–87 | 3.72 s | 3.9% | 1 | 5.95 | 1.60 | 900 MiB | 160% | — |
| 7 | 4. Wybór pakietu do lokalnego porównania SHAP vs LIME | 88–98 | 76 ms | 0.1% | 1 | 0.17 | 2.27 | — | — | — |
| 8 | Inicjalizacja LIME dla danych drzewiastych (XGB, RF) oraz przeskalowanych (MLP) | 99–116 | 1.03 s | 1.1% | 1 | 1.20 | 1.17 | 1.22 GiB | 126% | — |
| 9 | 5a. Lokalne XAI (SHAP + LIME) - XGBoost | 117–138 | 3.78 s | 3.9% | 1 | 7.33 | 1.94 | 898 MiB | 193% | — |
| 10 | 5b. Lokalne XAI (SHAP + LIME) - Random Forest | 139–163 | 3.16 s | 3.3% | 1 | 5.56 | 1.76 | 977 MiB | 176% | — |
| 11 | 5c. Lokalne XAI (SHAP + LIME) - MLP | 164–197 | 5.45 s | 5.6% | 1 | 19.27 | 3.54 | 1.04 GiB | 365% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 02_local_xai_comparison.py:47 | `mlp_model.fit(X_train_mlp, y_train)` | 1 min 03.7 s | 65.9% | 1 | 863 MiB | 120% |
| 02_local_xai_comparison.py:3 | `import xgboost as xgb` | 3.99 s | 4.1% | 1 | 153 MiB | 76% |
| 02_local_xai_comparison.py:43 | `rf_model.fit(X_train, y_train)` | 3.54 s | 3.7% | 1 | 961 MiB | 1291% |
| 02_local_xai_comparison.py:166 | `bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)),` | 3.38 s | 3.5% | 1 | 1.04 GiB | 400% |
| 02_local_xai_comparison.py:39 | `xgb_model.fit(X_train, y_train)` | 2.27 s | 2.3% | 1 | 731 MiB | 1217% |
| 02_local_xai_comparison.py:1 | `import pandas as pd` | 1.60 s | 1.7% | 1 | 88 MiB | 65% |
| 02_local_xai_comparison.py:76 | `fig_single.savefig(cm_file, bbox_inches='tight', dpi=300)` | 1.47 s | 1.5% | 3 | 840 MiB | 168% |
| 02_local_xai_comparison.py:4 | `import shap` | 1.35 s | 1.4% | 1 | 174 MiB | 77% |
| 02_local_xai_comparison.py:84 | `fig_all.savefig("confusion_matrix_02_clean_unsw.png", bbox_inches='tig` | 1.22 s | 1.3% | 1 | 900 MiB | 98% |
| 02_local_xai_comparison.py:14 | `train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\` | 1.19 s | 1.2% | 1 | 249 MiB | 91% |
| 02_local_xai_comparison.py:142 | `shap_vals_rf = explainer_shap_rf(X_test.iloc[instance_idx:instance_idx` | 1.00 s | 1.0% | 1 | 917 MiB | 97% |
| 02_local_xai_comparison.py:182 | `plt.savefig(f"shap_waterfall_02_mlp_sample_{instance_idx}.png", bbox_i` | 978 ms | 1.0% | 1 | 1.00 GiB | 96% |
| 02_local_xai_comparison.py:148 | `plt.savefig(f"shap_waterfall_02_rf_sample_{instance_idx}.png", bbox_in` | 951 ms | 1.0% | 1 | 970 MiB | 96% |
| 02_local_xai_comparison.py:126 | `plt.savefig(f"shap_waterfall_02_xgb_sample_{instance_idx}.png", bbox_i` | 927 ms | 1.0% | 1 | 896 MiB | 97% |
| 02_local_xai_comparison.py:125 | `plt.savefig(f"shap_waterfall_sample_{instance_idx}.png", bbox_inches='` | 924 ms | 1.0% | 1 | 893 MiB | 98% |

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

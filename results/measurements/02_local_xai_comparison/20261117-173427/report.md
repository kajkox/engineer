# Raport pomiaru: `02_local_xai_comparison`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\02_local_xai_comparison.py`
- **Start / koniec:** 2026-11-17T17:34:27+01:00 → 2026-11-17T17:36:47+01:00
- **Status:** ❌ zakończony błędem (kod wyjścia 1)
- **Wersja kodu:** commit `31336c98d6` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `50272359c33e0837…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 2 min 19.0 s |
| Czas CPU — proces główny (wszystkie wątki) | 4 min 31.5 s |
| Czas CPU — drzewo procesów (z próbkowania) | 4 min 33.0 s |
| Średnio wykorzystane rdzenie | 1.96 |
| Średnie CPU procesu (% jednego rdzenia) | 196% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 12.3% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1590% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.33 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.33 GiB |
| Średni RAM drzewa procesów | 931 MiB |
| Szczytowy RAM zajęty w systemie | 11.23 GiB |
| Odczyt / zapis dysku (I/O) | 235 MiB / 1 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 557 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 3.9%, RAM systemu 9.94 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `10316` | główny (eksperyment) | `python.exe` | 2 min 19.0 s (100.0%) | 271.52 | 1.95 | 195% / 1590% | 931 MiB / 1.33 GiB | — | 71 | 234 MiB / 1 MiB |
| `29460` | potomny (worker) | `powershell.exe` | 1.50 s (1.1%) | 1.44 | 0.96 | 96% / 194% | 67 MiB / 103 MiB | — | 29 | 1 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–12 | 7.89 s | 5.7% | 1 | 5.66 | 0.72 | 175 MiB | 71% | — |
| 1 | 1. Wczytanie danych UNSW-NB15 z USUNIĘCIEM artefaktów TTL ('sttl', 'dttl', 'ct_… | 13–22 | 2.57 s | 1.8% | 1 | 2.06 | 0.80 | 318 MiB | 79% | — |
| 2 | Standaryzacja dla modelu MLP (z zachowaniem nazw kolumn dla XAI) | 23–35 | 1.04 s | 0.7% | 1 | 0.98 | 0.95 | 873 MiB | 96% | — |
| 3 | 2a. Trening czystego modelu - XGBoost | 36–40 | 2.12 s | 1.5% | 1 | 28.89 | 13.65 | 732 MiB | 1346% | — |
| 4 | 2b. Trening czystego modelu - Random Forest | 41–44 | 3.48 s | 2.5% | 1 | 42.97 | 12.35 | 960 MiB | 1284% | — |
| 5 | 2c. Trening czystego modelu - MLP (Sieć neuronowa) | 45–48 | 1 min 04.8 s | 46.6% | 1 | 77.61 | 1.20 | 864 MiB | 120% | — |
| 6 | 3. Weryfikacja czystych modeli - Macierze pomyłek (XGBoost, Random Forest, MLP) | 49–87 | 3.89 s | 2.8% | 1 | 5.92 | 1.52 | 890 MiB | 157% | — |
| 7 | 4. Wybór pakietu do lokalnego porównania SHAP vs LIME | 88–98 | 78 ms | 0.1% | 1 | 0.25 | 3.21 | — | — | — |
| 8 | Inicjalizacja LIME dla danych drzewiastych (XGB, RF) oraz przeskalowanych (MLP) | 99–116 | 1.11 s | 0.8% | 1 | 1.22 | 1.10 | 1.22 GiB | 122% | — |
| 9 | 5a. Lokalne XAI (SHAP + LIME) - XGBoost | 117–138 | 3.81 s | 2.7% | 1 | 7.06 | 1.85 | 914 MiB | 187% | — |
| 10 | 5b. Lokalne XAI (SHAP + LIME) - Random Forest | 139–163 | 3.27 s | 2.4% | 1 | 5.88 | 1.79 | 996 MiB | 179% | — |
| 11 | 5c. Lokalne XAI (SHAP + LIME) - MLP | 164–191 | 44.93 s | 32.3% | 1 | 93.00 | 2.07 | 1.33 GiB | 209% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 02_local_xai_comparison.py:47 | `mlp_model.fit(X_train_mlp, y_train)` | 1 min 04.8 s | 46.6% | 1 | 864 MiB | 120% |
| 02_local_xai_comparison.py:166 | `bg_mlp = shap.kmeans(X_train_mlp, 20)` | 44.92 s | 32.3% | 1 | 1.33 GiB | 210% |
| 02_local_xai_comparison.py:3 | `import xgboost as xgb` | 4.94 s | 3.6% | 1 | 157 MiB | 69% |
| 02_local_xai_comparison.py:43 | `rf_model.fit(X_train, y_train)` | 3.48 s | 2.5% | 1 | 960 MiB | 1284% |
| 02_local_xai_comparison.py:39 | `xgb_model.fit(X_train, y_train)` | 2.12 s | 1.5% | 1 | 732 MiB | 1346% |
| 02_local_xai_comparison.py:1 | `import pandas as pd` | 1.59 s | 1.1% | 1 | 88 MiB | 70% |
| 02_local_xai_comparison.py:76 | `fig_single.savefig(cm_file, bbox_inches='tight', dpi=300)` | 1.59 s | 1.1% | 3 | 849 MiB | 89% |
| 02_local_xai_comparison.py:14 | `train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\` | 1.57 s | 1.1% | 1 | 245 MiB | 74% |
| 02_local_xai_comparison.py:4 | `import shap` | 1.35 s | 1.0% | 1 | 175 MiB | 83% |
| 02_local_xai_comparison.py:84 | `fig_all.savefig("confusion_matrix_02_clean_unsw.png", bbox_inches='tig` | 1.24 s | 0.9% | 1 | 890 MiB | 94% |
| 02_local_xai_comparison.py:148 | `plt.savefig(f"shap_waterfall_02_rf_sample_{instance_idx}.png", bbox_in` | 990 ms | 0.7% | 1 | 971 MiB | 97% |
| 02_local_xai_comparison.py:142 | `shap_vals_rf = explainer_shap_rf(X_test.iloc[instance_idx:instance_idx` | 984 ms | 0.7% | 1 | 918 MiB | 97% |
| 02_local_xai_comparison.py:126 | `plt.savefig(f"shap_waterfall_02_xgb_sample_{instance_idx}.png", bbox_i` | 909 ms | 0.7% | 1 | 892 MiB | 92% |
| 02_local_xai_comparison.py:125 | `plt.savefig(f"shap_waterfall_sample_{instance_idx}.png", bbox_inches='` | 905 ms | 0.7% | 1 | 892 MiB | 91% |
| 02_local_xai_comparison.py:26 | `scaler.fit_transform(X_train.fillna(0)),` | 877 ms | 0.6% | 1 | 873 MiB | 95% |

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

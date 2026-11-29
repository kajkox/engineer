# Raport pomiaru: `11_baseline_and_global_xai`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\11_baseline_and_global_xai.py`
- **Start / koniec:** 2026-11-19T00:55:50+01:00 → 2026-11-19T00:56:35+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `930fdae58e1762e7…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 43.05 s |
| Czas CPU — proces główny (wszystkie wątki) | 1 min 59.9 s |
| Czas CPU — drzewo procesów (z próbkowania) | 2 min 00.7 s |
| Średnio wykorzystane rdzenie | 2.80 |
| Średnie CPU procesu (% jednego rdzenia) | 279% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 17.5% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1418% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.66 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.66 GiB |
| Średni RAM drzewa procesów | 1.26 GiB |
| Szczytowy RAM zajęty w systemie | 12.80 GiB |
| Odczyt / zapis dysku (I/O) | 433 MiB / 2 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 173 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 14.1%, RAM systemu 11.27 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `28728` | główny (eksperyment) | `python.exe` | 43.05 s (100.0%) | 119.88 | 2.78 | 277% / 1418% | 1.26 GiB / 1.66 GiB | — | 71 | 432 MiB / 2 MiB |
| `23532` | potomny (worker) | `powershell.exe` | 1.00 s (2.3%) | 0.81 | 0.81 | 81% / 113% | 67 MiB / 103 MiB | — | 33 | 1 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–13 | 3.84 s | 8.9% | 1 | 2.95 | 0.77 | 174 MiB | 76% | — |
| 1 | Konfiguracja rozmiaru próbki SHAP: | 14–22 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 2 | Ścieżka do pliku z danymi CiC-DDoS2019 (próbkowany zbiór) | 23–25 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 3 | Wypierdalanie kolumn które mogą podpowiadać modelowi | 26–39 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 4 | 1. Wczytanie CAŁYCH danych | 40–42 | 6.97 s | 16.2% | 1 | 6.89 | 0.99 | 1.45 GiB | 99% | — |
| 5 | Rozdzielenie cech (X) od kolumny docelowej | 43–46 | 2 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 6 | 3. TRANSFORMACJA ETYKIET (Tekst -> 0/1) | 47–50 | 176 ms | 0.4% | 1 | 0.17 | 0.98 | 601 MiB | 100% | — |
| 7 | 4. PODZIAŁ NA TRAIN I TEST (80% trening, 20% test) | 51–59 | 622 ms | 1.4% | 1 | 0.61 | 0.98 | 852 MiB | 97% | — |
| 8 | 5. Preprocesing (One-Hot Encoding dla cech tekstowych + naprawa inf/NaN + Stand… | 60–66 | 68 ms | 0.2% | 1 | 0.08 | 1.15 | — | — | — |
| 9 | NAPRAWA BŁĘDÓW ZBIORU CIC-DDoS2019 (Dzielenie przez zero) | 67–85 | 699 ms | 1.6% | 1 | 0.64 | 0.92 | 1.25 GiB | 94% | — |
| 10 | 6a. Trening bazowego modelu - XGBoost | 86–90 | 3.33 s | 7.7% | 1 | 37.72 | 11.33 | 1.49 GiB | 1076% | — |
| 11 | 6b. Trening bazowego modelu - Random Forest | 91–94 | 3.38 s | 7.8% | 1 | 38.38 | 11.36 | 1.66 GiB | 1173% | — |
| 12 | 6c. Trening bazowego modelu - MLP (Sieć neuronowa) | 95–98 | 13.71 s | 31.9% | 1 | 14.72 | 1.07 | 1.46 GiB | 108% | — |
| 13 | 6d. Weryfikacja modeli - Macierze pomyłek (XGBoost, Random Forest, MLP) | 99–135 | 2.07 s | 4.8% | 1 | 3.62 | 1.75 | 1.47 GiB | 178% | — |
| 14 | Przygotowanie próbek do globalnego SHAP | 136–140 | 1 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 15 | 7a. Generowanie globalnego SHAP - XGBoost (TreeExplainer, N=1000) | 141–156 | 2.21 s | 5.1% | 1 | 3.48 | 1.58 | 1.49 GiB | 157% | — |
| 16 | 7b. Generowanie globalnego SHAP - Random Forest (TreeExplainer, N=1000) | 157–177 | 2.55 s | 5.9% | 1 | 2.50 | 0.98 | 1.50 GiB | 97% | — |
| 17 | 7c. Generowanie globalnego SHAP - MLP (KernelExplainer, próbka zoptymalizowana… | 178–193 | 3.42 s | 7.9% | 1 | 8.09 | 2.37 | 1.53 GiB | 257% | — |
| 18 | 7d. Analiza wydajności SHAP (Uzasadnienie mniejszej próbki dla MLP w pracy inży… | 194–221 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | 1.44 GiB | 76% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 11_baseline_and_global_xai.py:97 | `mlp_model.fit(X_train_mlp, y_train)` | 13.71 s | 31.9% | 1 | 1.46 GiB | 108% |
| 11_baseline_and_global_xai.py:41 | `full_df = pd.read_csv(FILE_PATH, low_memory=False)` | 6.97 s | 16.2% | 1 | 1.45 GiB | 99% |
| 11_baseline_and_global_xai.py:93 | `rf_model.fit(X_train_clean, y_train)` | 3.38 s | 7.8% | 1 | 1.66 GiB | 1173% |
| 11_baseline_and_global_xai.py:89 | `xgb_model.fit(X_train, y_train)` | 3.33 s | 7.7% | 1 | 1.49 GiB | 1076% |
| 11_baseline_and_global_xai.py:5 | `import xgboost as xgb` | 2.14 s | 5.0% | 1 | 153 MiB | 84% |
| 11_baseline_and_global_xai.py:181 | `bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(5000, len(X_train_mlp)),` | 1.42 s | 3.3% | 1 | 1.53 GiB | 317% |
| 11_baseline_and_global_xai.py:161 | `shap_values_rf_raw = explainer_rf.shap_values(X_sample_rf, check_addit` | 1.39 s | 3.2% | 1 | 1.42 GiB | 98% |
| 11_baseline_and_global_xai.py:182 | `explainer_mlp = shap.KernelExplainer(lambda x: mlp_model.predict_proba` | 1.13 s | 2.6% | 201 | 1.43 GiB | 320% |
| 11_baseline_and_global_xai.py:153 | `plt.savefig("shap_global_11_xgb.png", bbox_inches='tight', dpi=300)` | 976 ms | 2.3% | 1 | 1.49 GiB | 98% |
| 11_baseline_and_global_xai.py:174 | `plt.savefig("shap_global_11_rf.png", bbox_inches='tight', dpi=300)` | 962 ms | 2.2% | 1 | 1.50 GiB | 97% |
| 11_baseline_and_global_xai.py:152 | `plt.savefig("shap_global.png", bbox_inches='tight', dpi=300)` | 948 ms | 2.2% | 1 | 1.49 GiB | 139% |
| 11_baseline_and_global_xai.py:3 | `import pandas as pd` | 914 ms | 2.1% | 1 | 85 MiB | 52% |
| 11_baseline_and_global_xai.py:124 | `fig_single.savefig(cm_file, bbox_inches='tight', dpi=300)` | 835 ms | 1.9% | 3 | 1.40 GiB | 258% |
| 11_baseline_and_global_xai.py:132 | `fig_all.savefig("confusion_matrix_11_baseline_cic.png", bbox_inches='t` | 747 ms | 1.7% | 1 | 1.47 GiB | 98% |
| 11_baseline_and_global_xai.py:190 | `plt.savefig("shap_global_11_mlp.png", bbox_inches='tight', dpi=300)` | 698 ms | 1.6% | 1 | 1.51 GiB | 98% |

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

# Raport pomiaru: `12_local_xai_comparison`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\12_local_xai_comparison.py`
- **Start / koniec:** 2026-11-19T00:56:39+01:00 → 2026-11-19T00:57:21+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `fbc1505b52e875c0…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 40.45 s |
| Czas CPU — proces główny (wszystkie wątki) | 1 min 58.7 s |
| Czas CPU — drzewo procesów (z próbkowania) | 1 min 59.4 s |
| Średnio wykorzystane rdzenie | 2.95 |
| Średnie CPU procesu (% jednego rdzenia) | 295% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 18.4% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1473% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.71 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.71 GiB |
| Średni RAM drzewa procesów | 1.25 GiB |
| Szczytowy RAM zajęty w systemie | 12.93 GiB |
| Odczyt / zapis dysku (I/O) | 501 MiB / 2 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 162 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 14.5%, RAM systemu 11.31 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `17664` | główny (eksperyment) | `python.exe` | 40.45 s (100.0%) | 118.72 | 2.93 | 293% / 1473% | 1.25 GiB / 1.71 GiB | — | 71 | 500 MiB / 2 MiB |
| `29472` | potomny (worker) | `powershell.exe` | 750 ms (1.9%) | 0.67 | 0.90 | 90% / 113% | 77 MiB / 100 MiB | — | 31 | 1 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–13 | 3.83 s | 9.5% | 1 | 2.75 | 0.72 | 174 MiB | 71% | — |
| 1 | Ścieżka do pliku z danymi CiC-DDoS2019 (próbkowany zbiór) | 14–16 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 2 | Wypierdalanie kolumn które mogą podpowiadać modelowi | 17–30 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 3 | 1. Wczytanie CAŁYCH danych | 31–33 | 7.27 s | 18.0% | 1 | 7.25 | 1.00 | 1.45 GiB | 100% | — |
| 4 | Rozdzielenie cech (X) od kolumny docelowej | 34–37 | 2 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 5 | 3. TRANSFORMACJA ETYKIET (Tekst -> 0/1) | 38–41 | 177 ms | 0.4% | 1 | 0.17 | 0.97 | 624 MiB | 100% | — |
| 6 | 4. PODZIAŁ NA TRAIN I TEST (80% trening, 20% test) | 42–50 | 767 ms | 1.9% | 1 | 0.77 | 1.00 | 879 MiB | 100% | — |
| 7 | 5. Preprocesing (One-Hot Encoding + naprawa inf/NaN + Standaryzacja dla MLP) | 51–57 | 71 ms | 0.2% | 1 | 0.08 | 1.11 | — | — | — |
| 8 | NAPRAWA BŁĘDÓW ZBIORU CIC-DDoS2019 (Dzielenie przez zero) | 58–76 | 738 ms | 1.8% | 1 | 0.73 | 1.00 | 1.29 GiB | 100% | — |
| 9 | 6a. Trening czystego modelu - XGBoost | 77–81 | 3.01 s | 7.4% | 1 | 36.89 | 12.25 | 1.49 GiB | 1177% | — |
| 10 | 6b. Trening czystego modelu - Random Forest | 82–85 | 3.38 s | 8.4% | 1 | 38.28 | 11.31 | 1.71 GiB | 1143% | — |
| 11 | 6c. Trening czystego modelu - MLP (Sieć neuronowa) | 86–89 | 13.73 s | 33.9% | 1 | 14.39 | 1.05 | 1.46 GiB | 105% | — |
| 12 | 6d. Weryfikacja modeli - Macierze pomyłek (XGBoost, Random Forest, MLP) | 90–128 | 1.95 s | 4.8% | 1 | 3.92 | 2.01 | 1.47 GiB | 199% | — |
| 13 | 7. Wybór pakietu do lokalnego porównania SHAP vs LIME | 129–140 | 32 ms | 0.1% | 1 | 0.48 | 15.36 | — | — | — |
| 14 | Inicjalizacja LIME (podpróbka treningowa dla szybkości i stabilności przy ~400k… | 141–161 | 131 ms | 0.3% | 1 | 0.81 | 6.19 | 1.42 GiB | 374% | — |
| 15 | 8a. Lokalne XAI (SHAP + LIME) - XGBoost | 162–183 | 2.03 s | 5.0% | 1 | 4.62 | 2.28 | 1.52 GiB | 255% | — |
| 16 | 8b. Lokalne XAI (SHAP + LIME) - Random Forest | 184–208 | 921 ms | 2.3% | 1 | 0.89 | 0.97 | 1.50 GiB | 92% | — |
| 17 | 8c. Lokalne XAI (SHAP + LIME) - MLP | 209–242 | 2.41 s | 5.9% | 1 | 6.67 | 2.77 | 1.58 GiB | 296% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 12_local_xai_comparison.py:88 | `mlp_model.fit(X_train_mlp, y_train)` | 13.73 s | 33.9% | 1 | 1.46 GiB | 105% |
| 12_local_xai_comparison.py:32 | `full_df = pd.read_csv(FILE_PATH, low_memory=False)` | 7.27 s | 18.0% | 1 | 1.45 GiB | 100% |
| 12_local_xai_comparison.py:84 | `rf_model.fit(X_train_clean, y_train)` | 3.38 s | 8.4% | 1 | 1.71 GiB | 1143% |
| 12_local_xai_comparison.py:80 | `xgb_model.fit(X_train, y_train)` | 3.01 s | 7.4% | 1 | 1.49 GiB | 1177% |
| 12_local_xai_comparison.py:2 | `import xgboost as xgb` | 2.17 s | 5.4% | 1 | 152 MiB | 81% |
| 12_local_xai_comparison.py:211 | `bg_mlp = shap.kmeans(lime_train_mlp_sample.sample(n=min(5000, len(lime` | 1.44 s | 3.5% | 1 | 1.58 GiB | 387% |
| 12_local_xai_comparison.py:1 | `import pandas as pd` | 903 ms | 2.2% | 1 | 85 MiB | 46% |
| 12_local_xai_comparison.py:117 | `fig_single.savefig(cm_file, bbox_inches='tight', dpi=300)` | 791 ms | 2.0% | 3 | 1.42 GiB | 350% |
| 12_local_xai_comparison.py:43 | `X_train_raw, X_test_raw, y_train, y_test = train_test_split(` | 766 ms | 1.9% | 2 | 879 MiB | 100% |
| 12_local_xai_comparison.py:3 | `import shap` | 752 ms | 1.9% | 1 | 174 MiB | 65% |
| 12_local_xai_comparison.py:125 | `fig_all.savefig("confusion_matrix_12_local_cic.png", bbox_inches='tigh` | 706 ms | 1.7% | 1 | 1.47 GiB | 98% |
| 12_local_xai_comparison.py:170 | `plt.savefig(f"shap_waterfall_{instance_idx}.png", bbox_inches='tight',` | 523 ms | 1.3% | 1 | 1.48 GiB | 91% |
| 12_local_xai_comparison.py:193 | `plt.savefig(f"shap_waterfall_12_rf_{instance_idx}.png", bbox_inches='t` | 496 ms | 1.2% | 1 | 1.48 GiB | 97% |
| 12_local_xai_comparison.py:171 | `plt.savefig(f"shap_waterfall_12_xgb_{instance_idx}.png", bbox_inches='` | 475 ms | 1.2% | 1 | 1.52 GiB | 100% |
| 12_local_xai_comparison.py:227 | `plt.savefig(f"shap_waterfall_12_mlp_{instance_idx}.png", bbox_inches='` | 465 ms | 1.2% | 1 | 1.54 GiB | 225% |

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

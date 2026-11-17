# Raport pomiaru: `01_baseline_and_global_xai`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\01_baseline_and_global_xai.py`
- **Start / koniec:** 2026-11-17T17:00:53+01:00 → 2026-11-17T17:01:12+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `feedd3aab3` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `5640801b28e33ef5…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 17.55 s |
| Czas CPU — proces główny (wszystkie wątki) | 48.09 s |
| Czas CPU — drzewo procesów (z próbkowania) | 48.14 s |
| Średnio wykorzystane rdzenie | 2.74 |
| Średnie CPU procesu (% jednego rdzenia) | 275% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 17.2% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1388% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 552 MiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 552 MiB |
| Średni RAM drzewa procesów | 295 MiB |
| Szczytowy RAM zajęty w systemie | 12.19 GiB |
| Odczyt / zapis dysku (I/O) | 112 MiB / 0 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 71 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 10.1%, RAM systemu 11.78 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `9780` | główny (eksperyment) | `python.exe` | 17.55 s (100.0%) | 48.12 | 2.74 | 275% / 1388% | 295 MiB / 552 MiB | — | 52 | 112 MiB / 0 MiB |
| `18608` | potomny (worker) | `cmd.exe` | 250 ms (1.4%) | 0.02 | 0.06 | 6% / 6% | 7 MiB / 8 MiB | — | 4 | 0 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–7 | 7.96 s | 45.3% | 1 | 5.58 | 0.70 | 176 MiB | 72% | — |
| 1 | 1. Wczytanie pełnych danych (bez usuwania sttl!) | 8–17 | 2.80 s | 16.0% | 1 | 2.58 | 0.92 | 283 MiB | 89% | — |
| 2 | 2. Preprocesing (One-Hot Encoding) | 18–23 | 394 ms | 2.2% | 1 | 0.39 | 0.99 | 321 MiB | 100% | — |
| 3 | 3. Trening bazowego modelu z balansem klas | 24–28 | 2.44 s | 13.9% | 1 | 31.50 | 12.90 | 552 MiB | 1210% | — |
| 4 | 3b. Weryfikacja modelu - Macierz pomyłek | 29–49 | 957 ms | 5.4% | 1 | 3.31 | 3.46 | 499 MiB | 506% | — |
| 5 | 4. Generowanie SHAP (Odkrycie artefaktu sttl) | 50–60 | 3.00 s | 17.1% | 1 | 4.73 | 1.58 | 552 MiB | 152% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 01_baseline_and_global_xai.py:3 | `import xgboost as xgb` | 4.57 s | 26.0% | 1 | 151 MiB | 78% |
| 01_baseline_and_global_xai.py:59 | `plt.savefig("shap_global.png", bbox_inches='tight', dpi=300)` | 2.46 s | 14.0% | 1 | 552 MiB | 94% |
| 01_baseline_and_global_xai.py:27 | `model.fit(X_train_encoded, y_train)` | 2.44 s | 13.9% | 1 | 552 MiB | 1210% |
| 01_baseline_and_global_xai.py:4 | `import shap` | 1.79 s | 10.2% | 1 | 176 MiB | 70% |
| 01_baseline_and_global_xai.py:9 | `train_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\` | 1.75 s | 10.0% | 1 | 250 MiB | 85% |
| 01_baseline_and_global_xai.py:1 | `import pandas as pd` | 1.60 s | 9.1% | 1 | 88 MiB | 56% |
| 01_baseline_and_global_xai.py:10 | `test_df = pd.read_csv("C:\\Users\\kajte\\Documents\\GitHub\\engineer\\` | 1.05 s | 6.0% | 1 | 283 MiB | 95% |
| 01_baseline_and_global_xai.py:46 | `plt.savefig("confusion_matrix_01_baseline_unsw.png", bbox_inches='tigh` | 646 ms | 3.7% | 1 | 499 MiB | 212% |
| 01_baseline_and_global_xai.py:57 | `shap.summary_plot(shap_values, X_sample, show=False)` | 372 ms | 2.1% | 1 | 476 MiB | 471% |
| 01_baseline_and_global_xai.py:19 | `X_train_encoded = pd.get_dummies(X_train)` | 162 ms | 0.9% | 1 | — | — |
| 01_baseline_and_global_xai.py:21 | `X_train_encoded = X_train_encoded.astype('float32')` | 101 ms | 0.6% | 1 | — | — |
| 01_baseline_and_global_xai.py:56 | `shap_values = explainer.shap_values(X_sample)` | 98 ms | 0.6% | 1 | — | — |
| 01_baseline_and_global_xai.py:45 | `plt.tight_layout()` | 89 ms | 0.5% | 1 | — | — |
| 01_baseline_and_global_xai.py:20 | `X_test_encoded = pd.get_dummies(X_test).reindex(columns=X_train_encode` | 80 ms | 0.5% | 1 | 321 MiB | 100% |
| 01_baseline_and_global_xai.py:30 | `y_pred = model.predict(X_test_encoded)` | 76 ms | 0.4% | 1 | — | — |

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
- Pomiar GPU niedostępny: nvml: nie znaleziono biblioteki NVML (Could not find module 'nvml.dll' (or one of its dependencies). Try using the full path with constructor syntax.); pdh: licznik \GPU Engine(*)\Utilization Percentage niedostępny (0xC0000BC8).

## Pliki

- `summary.json` — pełne wyniki (do dalszej analizy)
- `report.md` — raport czytelny dla człowieka
- `processes.csv` — czas i zasoby w podziale na procesy systemowe (PID)
- `sections.csv` — czas i zasoby per sekcja kodu
- `lines.csv` — najbardziej czasochłonne linie
- `timeseries.csv` — przebieg zasobów w czasie (każda próbka)
- `resources.png` — wykres zasobów w czasie z podziałem na sekcje

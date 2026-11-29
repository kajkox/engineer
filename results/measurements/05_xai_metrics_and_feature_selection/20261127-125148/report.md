# Raport pomiaru: `05_xai_metrics_and_feature_selection`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\05_xai_metrics_and_feature_selection.py`
- **Start / koniec:** 2026-11-27T12:51:48+01:00 → 2026-11-27T13:00:38+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `4fc38ba841a5b867…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 8 min 48.8 s |
| Czas CPU — proces główny (wszystkie wątki) | 27 min 12.4 s |
| Czas CPU — drzewo procesów (z próbkowania) | 27 min 13.2 s |
| Średnio wykorzystane rdzenie | 3.09 |
| Średnie CPU procesu (% jednego rdzenia) | 309% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 19.3% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1647% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.94 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.94 GiB |
| Średni RAM drzewa procesów | 1.17 GiB |
| Szczytowy RAM zajęty w systemie | 11.51 GiB |
| Odczyt / zapis dysku (I/O) | 154 MiB / 1 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 2116 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 8.8%, RAM systemu 11.39 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `20532` | główny (eksperyment) | `python.exe` | 8 min 48.8 s (100.0%) | 1632.38 | 3.09 | 308% / 1647% | 1.17 GiB / 1.94 GiB | — | 71 | 153 MiB / 1 MiB |
| `21228` | potomny (worker) | `powershell.exe` | 1.50 s (0.3%) | 0.86 | 0.57 | 57% / 94% | 75 MiB / 104 MiB | — | 31 | 1 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–28 | 10.67 s | 2.0% | 1 | 3.11 | 0.29 | 174 MiB | 29% | — |
| 1 | 1. Wczytanie i przygotowanie danych UNSW-NB15 (bez artefaktów TTL) | 29–42 | 1.48 s | 0.3% | 1 | 1.47 | 0.99 | 873 MiB | 91% | — |
| 2 | 2. Trening modeli bazowych (pełny zestaw cech bez TTL) i Macierze Pomyłek | 43–69 | 31.63 s | 6.0% | 1 | 96.47 | 3.05 | 959 MiB | 304% | — |
| 3 | 3. Selekcja cech oparta na wartościach SHAP (SHAP Feature Selection - Top-K vs… | 70–71 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 4 | Aby uniknąć zarówno przeuczenia na próbie uczącej, jak i wycieku informacji ze… | 72–86 | 2.52 s | 0.5% | 1 | 29.64 | 11.78 | 1019 MiB | 1160% | — |
| 5 | Explainer dla pełnego modelu bazowego XGBoost (używany w dalszej ocenie spójnoś… | 87–108 | 961 ms | 0.2% | 7 | 1.62 | 1.69 | 1.73 GiB | 102% | — |
| 6 | XGBoost Top-K (SHAP) | 109–116 | 5.09 s | 1.0% | 6 | 68.97 | 13.54 | 1.53 GiB | 1167% | — |
| 7 | Random Forest Top-K (SHAP) | 117–124 | 14.81 s | 2.8% | 6 | 183.66 | 12.40 | 1.69 GiB | 1286% | — |
| 8 | MLP Top-K (SHAP) | 125–132 | 1 min 27.1 s | 16.5% | 6 | 97.41 | 1.12 | 1.60 GiB | 115% | — |
| 9 | Punkt odniesienia: losowy wybór K cech (średnia i odch. std. z R=5 losowań) | 133–194 | 5 min 35.3 s | 63.4% | 7 | 958.25 | 2.86 | 1.47 GiB | 286% | — |
| 10 | Wykres macierzy pomyłek dla modeli wytrenowanych wyłącznie na Top-20 cechach SH… | 195–205 | 738 ms | 0.1% | 1 | 0.73 | 1.00 | 1.55 GiB | 98% | — |
| 11 | Wykres krzywej selekcji cech (F1 dla Top-K SHAP vs losowy wybór K cech oraz cza… | 206–234 | 575 ms | 0.1% | 1 | 0.58 | 1.01 | 1.57 GiB | 100% | — |
| 12 | 4. Metryka spójności wyjaśnień (Consistency: SHAP vs LIME oraz między modelami… | 235–289 | 3.10 s | 0.6% | 258 | 10.81 | 3.49 | 1.69 GiB | 497% | — |
| 13 | SHAP vectors | 290–295 | 7.53 s | 1.4% | 15 | 29.64 | 3.94 | 1.63 GiB | 537% | — |
| 14 | LIME vectors (wszystkie cechy w celu policzenia korelacji Spearmana oraz Top-K) | 296–338 | 2.52 s | 0.5% | 151 | 24.89 | 9.86 | 1.64 GiB | 531% | — |
| 15 | 5. Metryka stabilności wyjaśnień (Stability: powtarzalność dla R=10 uruchomień… | 339–344 | 1 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 16 | Identyfikacja cech ciągłych (pomijamy binarne flagi One-Hot 0/1 przy dodawaniu… | 345–359 | 503 ms | 0.1% | 34 | 0.50 | 0.99 | 1.84 GiB | 104% | — |
| 17 | Powtarzalność algorytmiczna (ten sam pakiet, różne random_state) | 360–368 | 1.58 s | 0.3% | 10 | 21.41 | 13.59 | 1.94 GiB | 1224% | — |
| 18 | Stabilność perturbacyjna (zaburzenie cech ciągłych N(0, 0.01*sigma)) | 369–435 | 12.88 s | 2.4% | 116 | 27.09 | 2.10 | 1.67 GiB | 230% | — |
| 19 | 6. Metryka wierności wyjaśnień (Faithfulness: test Feature Deletion / Masking w… | 436–438 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 20 | Poziom odniesienia (neutralizacja cechy ataku) = mediana/średnia ruchu normalne… | 439–458 | 925 ms | 0.2% | 196 | 7.12 | 7.70 | 1.68 GiB | 658% | — |
| 21 | Pobranie obliczonych wektorów SHAP i LIME dla danej obserwacji | 459–489 | 8.49 s | 1.6% | 196 | 68.53 | 8.08 | 1.64 GiB | 814% | — |
| 22 | Wykres podsumowujący stabilność (Jaccard Top-10) oraz wierność (Feature Deletio… | 490–523 | 479 ms | 0.1% | 1 | 0.47 | 0.98 | 1.71 GiB | 97% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 05_xai_metrics_and_feature_selection.py:156 | `m_mlp_r.fit(X_tr_mlp_r, y_train)` | 4 min 39.5 s | 52.8% | 25 | 1.21 GiB | 106% |
| 05_xai_metrics_and_feature_selection.py:128 | `m_mlp.fit(X_tr_mlp_k, y_train)` | 1 min 26.9 s | 16.4% | 6 | 1.60 GiB | 115% |
| 05_xai_metrics_and_feature_selection.py:152 | `m_rf_r.fit(X_tr_r, y_train)` | 35.91 s | 6.8% | 25 | 1.32 GiB | 1319% |
| 05_xai_metrics_and_feature_selection.py:52 | `mlp_model.fit(X_train_mlp, y_train)` | 26.06 s | 4.9% | 1 | 862 MiB | 134% |
| 05_xai_metrics_and_feature_selection.py:120 | `m_rf.fit(X_tr_k, y_train)` | 14.20 s | 2.7% | 6 | 1.69 GiB | 1335% |
| 05_xai_metrics_and_feature_selection.py:148 | `m_xgb_r.fit(X_tr_r, y_train)` | 13.59 s | 2.6% | 25 | 1.21 GiB | 1152% |
| 05_xai_metrics_and_feature_selection.py:17 | `import xgboost as xgb` | 7.82 s | 1.5% | 1 | 154 MiB | 26% |
| 05_xai_metrics_and_feature_selection.py:292 | `s_rf_raw = explainer_rf.shap_values(x_row_df, check_additivity=False)` | 7.25 s | 1.4% | 15 | 1.63 GiB | 537% |
| 05_xai_metrics_and_feature_selection.py:472 | `bucket.append(float(m_obj.predict_proba(df_masked)[0, 1]))` | 6.88 s | 1.3% | 540 | 1.64 GiB | 905% |
| 05_xai_metrics_and_feature_selection.py:112 | `m_xgb.fit(X_tr_k, y_train)` | 4.83 s | 0.9% | 6 | 1.53 GiB | 1154% |
| 05_xai_metrics_and_feature_selection.py:387 | `s_raw_p = explainer_rf.shap_values(x_pert, check_additivity=False)` | 4.78 s | 0.9% | 10 | 1.63 GiB | 104% |
| 05_xai_metrics_and_feature_selection.py:374 | `s_raw_s = explainer_rf.shap_values(x_ref, check_additivity=False)` | 4.74 s | 0.9% | 10 | 1.63 GiB | 107% |
| 05_xai_metrics_and_feature_selection.py:49 | `rf_model.fit(X_train, y_train)` | 3.18 s | 0.6% | 1 | 959 MiB | 1312% |
| 05_xai_metrics_and_feature_selection.py:242 | `bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(3000, len(X_train_mlp)),` | 2.25 s | 0.4% | 1 | 1.69 GiB | 323% |
| 05_xai_metrics_and_feature_selection.py:153 | `rand_f1["Random Forest"].append(f1_score(y_test, m_rf_r.predict(X_te_r` | 2.13 s | 0.4% | 25 | 1.32 GiB | 703% |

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

# Raport pomiaru: `05_xai_metrics_and_feature_selection`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\05_xai_metrics_and_feature_selection.py`
- **Start / koniec:** 2026-11-17T18:13:53+01:00 → 2026-11-17T18:16:36+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `c7a9cb86d572b591…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 2 min 41.5 s |
| Czas CPU — proces główny (wszystkie wątki) | 9 min 18.7 s |
| Czas CPU — drzewo procesów (z próbkowania) | 9 min 19.4 s |
| Średnio wykorzystane rdzenie | 3.46 |
| Średnie CPU procesu (% jednego rdzenia) | 346% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 21.6% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1622% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.67 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.67 GiB |
| Średni RAM drzewa procesów | 1.02 GiB |
| Szczytowy RAM zajęty w systemie | 11.84 GiB |
| Odczyt / zapis dysku (I/O) | 145 MiB / 1 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 647 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 4.8%, RAM systemu 10.12 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `11408` | główny (eksperyment) | `python.exe` | 2 min 41.5 s (100.0%) | 558.69 | 3.46 | 345% / 1622% | 1.02 GiB / 1.67 GiB | — | 71 | 144 MiB / 1 MiB |
| `21816` | potomny (worker) | `powershell.exe` | 750 ms (0.5%) | 0.67 | 0.90 | 90% / 112% | 82 MiB / 105 MiB | — | 28 | 1 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–27 | 3.25 s | 2.0% | 1 | 2.55 | 0.78 | 176 MiB | 77% | — |
| 1 | 1. Wczytanie i przygotowanie danych UNSW-NB15 (bez artefaktów TTL) | 28–41 | 1.62 s | 1.0% | 1 | 1.61 | 1.00 | 873 MiB | 100% | — |
| 2 | 2. Trening modeli bazowych (pełny zestaw cech bez TTL) i Macierze Pomyłek | 42–68 | 28.45 s | 17.6% | 1 | 89.30 | 3.14 | 962 MiB | 313% | — |
| 3 | 3. Selekcja cech oparta na wartościach SHAP (SHAP Feature Selection - Top-K) | 69–94 | 1.06 s | 0.7% | 7 | 2.12 | 2.01 | 1.45 GiB | 100% | — |
| 4 | XGBoost Top-K | 95–102 | 3.64 s | 2.3% | 6 | 53.11 | 14.61 | 1.26 GiB | 1172% | — |
| 5 | Random Forest Top-K | 103–110 | 13.47 s | 8.3% | 6 | 170.12 | 12.63 | 1.43 GiB | 1350% | — |
| 6 | MLP Top-K | 111–145 | 1 min 21.9 s | 50.7% | 7 | 90.17 | 1.10 | 1.32 GiB | 115% | — |
| 7 | Wykres macierzy pomyłek dla modeli wytrenowanych wyłącznie na Top-20 cechach SH… | 146–156 | 625 ms | 0.4% | 1 | 0.62 | 1.00 | 1.27 GiB | 131% | — |
| 8 | Wykres krzywej selekcji cech (F1 oraz czas treningu vs liczba cech K) | 157–180 | 462 ms | 0.3% | 1 | 0.44 | 0.95 | 1.28 GiB | 94% | — |
| 9 | 4. Metryka spójności wyjaśnień (Consistency: SHAP vs LIME oraz między modelami… | 181–235 | 1.99 s | 1.2% | 212 | 8.89 | 4.47 | 1.41 GiB | 466% | — |
| 10 | SHAP vectors | 236–241 | 6.83 s | 4.2% | 15 | 30.06 | 4.40 | 1.36 GiB | 663% | — |
| 11 | LIME vectors (wszystkie cechy w celu policzenia korelacji Spearmana oraz Top-K) | 242–284 | 2.30 s | 1.4% | 151 | 24.62 | 10.71 | 1.37 GiB | 418% | — |
| 12 | 5. Metryka stabilności wyjaśnień (Stability: powtarzalność dla R=10 uruchomień… | 285–300 | 319 ms | 0.2% | 34 | 0.42 | 1.32 | 1.49 GiB | 719% | — |
| 13 | Niewielkie zaburzenie Gaussa N(0, 0.01 * sigma) na cechach ciągłych | 301–340 | 7.32 s | 4.5% | 79 | 29.25 | 4.00 | 1.67 GiB | 404% | — |
| 14 | Średni Jaccard Top-10 względem pierwszego przebiegu referencyjnego | 341–357 | 4 ms | 0.0% | 13 | 0.00 | 0.00 | — | — | — |
| 15 | 6. Metryka wierności wyjaśnień (Faithfulness: test Feature Deletion / Masking) | 358–378 | 694 ms | 0.4% | 196 | 5.86 | 8.44 | 1.38 GiB | 663% | — |
| 16 | Pobranie obliczonych wektorów SHAP i LIME dla danej obserwacji | 379–409 | 7.15 s | 4.4% | 196 | 49.03 | 6.86 | 1.36 GiB | 691% | — |
| 17 | Wykres podsumowujący stabilność (Jaccard Top-10) oraz wierność (Feature Deletio… | 410–443 | 496 ms | 0.3% | 1 | 0.50 | 1.01 | 1.42 GiB | 92% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 05_xai_metrics_and_feature_selection.py:114 | `m_mlp.fit(X_tr_mlp_k, y_train)` | 1 min 21.3 s | 50.3% | 6 | 1.32 GiB | 114% |
| 05_xai_metrics_and_feature_selection.py:51 | `mlp_model.fit(X_train_mlp, y_train)` | 23.47 s | 14.5% | 1 | 866 MiB | 132% |
| 05_xai_metrics_and_feature_selection.py:106 | `m_rf.fit(X_tr_k, y_train)` | 12.94 s | 8.0% | 6 | 1.43 GiB | 1350% |
| 05_xai_metrics_and_feature_selection.py:238 | `s_rf_raw = explainer_rf.shap_values(x_row_df, check_additivity=False)` | 6.59 s | 4.1% | 15 | 1.36 GiB | 663% |
| 05_xai_metrics_and_feature_selection.py:392 | `bucket.append(float(m_obj.predict_proba(df_masked)[0, 1]))` | 5.82 s | 3.6% | 540 | 1.36 GiB | 626% |
| 05_xai_metrics_and_feature_selection.py:314 | `s_raw = explainer_rf.shap_values(x_pert, check_additivity=False)` | 4.22 s | 2.6% | 10 | 1.36 GiB | 153% |
| 05_xai_metrics_and_feature_selection.py:98 | `m_xgb.fit(X_tr_k, y_train)` | 3.44 s | 2.1% | 6 | 1.26 GiB | 1172% |
| 05_xai_metrics_and_feature_selection.py:48 | `rf_model.fit(X_train, y_train)` | 2.82 s | 1.7% | 1 | 962 MiB | 1413% |
| 05_xai_metrics_and_feature_selection.py:17 | `import xgboost as xgb` | 1.84 s | 1.1% | 1 | 149 MiB | 82% |
| 05_xai_metrics_and_feature_selection.py:188 | `bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(3000, len(X_train_mlp)),` | 1.40 s | 0.9% | 1 | 1.41 GiB | 408% |
| 05_xai_metrics_and_feature_selection.py:45 | `xgb_model.fit(X_train, y_train)` | 1.25 s | 0.8% | 1 | 731 MiB | 1261% |
| 05_xai_metrics_and_feature_selection.py:389 | `df_masked = pd.DataFrame([masked], columns=X_train.columns)` | 1.15 s | 0.7% | 540 | 1.36 GiB | 1097% |
| 05_xai_metrics_and_feature_selection.py:243 | `l_xgb_exp = lime_tree.explain_instance(x_row_df.values[0], xgb_model.p` | 1.05 s | 0.6% | 15 | 1.37 GiB | 233% |
| 05_xai_metrics_and_feature_selection.py:311 | `l_v = lime_weights_vector(l_tr.explain_instance(x_pert.values[0], xgb_` | 1.02 s | 0.6% | 10 | 1.37 GiB | 1365% |
| 05_xai_metrics_and_feature_selection.py:92 | `X_tr_mlp_k = scaler_k.fit_transform(X_tr_k.fillna(0))` | 826 ms | 0.5% | 6 | 1.45 GiB | 100% |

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

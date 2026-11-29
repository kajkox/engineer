# Raport pomiaru: `05_xai_metrics_and_feature_selection`

- **Skrypt:** `C:\Users\kajte\Documents\GitHub\engineer\source\05_xai_metrics_and_feature_selection.py`
- **Start / koniec:** 2026-11-17T18:28:50+01:00 → 2026-11-17T18:31:37+01:00
- **Status:** ✅ zakończony poprawnie (kod wyjścia 0)
- **Wersja kodu:** commit `a0bc697dc4` (main) — **z niezacommitowanymi zmianami**
- **SHA-256 skryptu:** `7b23d93f2318b0ef…`

## Podsumowanie

| Metryka | Wartość |
|---|---|
| Czas całkowity (wall-clock) | 2 min 45.4 s |
| Czas CPU — proces główny (wszystkie wątki) | 9 min 29.9 s |
| Czas CPU — drzewo procesów (z próbkowania) | 9 min 30.5 s |
| Średnio wykorzystane rdzenie | 3.45 |
| Średnie CPU procesu (% jednego rdzenia) | 345% |
| Średnie CPU procesu (% wszystkich 16 rdzeni) | 21.5% |
| Szczytowe CPU procesu (% jednego rdzenia) | 1624% |
| Szczytowy RAM procesu — dokładny (high-water mark) | 1.67 GiB |
| Szczytowy RAM drzewa procesów (próbkowanie) | 1.67 GiB |
| Średni RAM drzewa procesów | 1.04 GiB |
| Szczytowy RAM zajęty w systemie | 11.62 GiB |
| Odczyt / zapis dysku (I/O) | 144 MiB / 1 MiB |
| GPU — obciążenie urządzenia (średnie / szczyt) | — / — |
| GPU — obciążenie przez proces (średnie / szczyt) | — / — |
| GPU — szczytowa pamięć urządzenia | — |
| GPU — szczytowa pamięć procesu (dedyk. / współdz.) | — / — |
| Liczba próbek zasobów | 662 (co 0.25 s) |

*Stan bazowy przed startem (1.0 s): CPU systemu 4.0%, RAM systemu 10.22 GiB.*

## Podział na procesy (drzewo procesów eksperymentu)

Każdy proces uruchomiony w ramach eksperymentu (proces główny Pythona oraz ewentualne procesy potomne/workery, np. `joblib`/`loky`/`multiprocessing`).

| PID | Rola | Proces | Czas aktywności | CPU [s] | Śr. rdzenie | CPU śr. / szczyt | RAM śr. / szczyt | GPU szczyt | Wątki max | I/O (odczyt / zapis) |
|---|---|---|---|---|---|---|---|---|---|---|
| `22820` | główny (eksperyment) | `python.exe` | 2 min 45.4 s (100.0%) | 569.88 | 3.45 | 344% / 1624% | 1.04 GiB / 1.67 GiB | — | 71 | 143 MiB / 1 MiB |
| `8092` | potomny (worker) | `powershell.exe` | 750 ms (0.5%) | 0.64 | 0.85 | 85% / 119% | 82 MiB / 104 MiB | — | 30 | 1 MiB / 0 MiB |

## Czas i zasoby per sekcja kodu

Sekcje wyznaczono automatycznie z komentarzy w skrypcie (w kolejności w pliku). RAM = szczyt w sekcji, CPU = średnia (% jednego rdzenia), GPU = szczyt.

| # | Sekcja | Linie | Czas | % | Wejść | CPU [s] | Rdzenie | RAM szczyt | CPU śr. | GPU szczyt |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (początek pliku) | 1–27 | 3.19 s | 1.9% | 1 | 2.41 | 0.75 | 173 MiB | 75% | — |
| 1 | 1. Wczytanie i przygotowanie danych UNSW-NB15 (bez artefaktów TTL) | 28–41 | 1.38 s | 0.8% | 1 | 1.36 | 0.98 | 873 MiB | 96% | — |
| 2 | 2. Trening modeli bazowych (pełny zestaw cech bez TTL) i Macierze Pomyłek | 42–68 | 27.81 s | 16.8% | 1 | 88.41 | 3.18 | 961 MiB | 318% | — |
| 3 | 3. Selekcja cech oparta na wartościach SHAP (SHAP Feature Selection - Top-K) | 69–94 | 993 ms | 0.6% | 7 | 1.92 | 1.94 | 1.45 GiB | 102% | — |
| 4 | XGBoost Top-K | 95–102 | 3.60 s | 2.2% | 6 | 53.19 | 14.79 | 1.26 GiB | 1226% | — |
| 5 | Random Forest Top-K | 103–110 | 12.99 s | 7.9% | 6 | 167.03 | 12.86 | 1.42 GiB | 1366% | — |
| 6 | MLP Top-K | 111–145 | 1 min 21.7 s | 49.4% | 7 | 89.69 | 1.10 | 1.33 GiB | 114% | — |
| 7 | Wykres macierzy pomyłek dla modeli wytrenowanych wyłącznie na Top-20 cechach SH… | 146–156 | 622 ms | 0.4% | 1 | 0.62 | 1.00 | 1.28 GiB | 131% | — |
| 8 | Wykres krzywej selekcji cech (F1 oraz czas treningu vs liczba cech K) | 157–180 | 453 ms | 0.3% | 1 | 0.45 | 1.00 | 1.29 GiB | 100% | — |
| 9 | 4. Metryka spójności wyjaśnień (Consistency: SHAP vs LIME oraz między modelami… | 181–235 | 2.19 s | 1.3% | 258 | 9.12 | 4.16 | 1.41 GiB | 378% | — |
| 10 | SHAP vectors | 236–241 | 6.83 s | 4.1% | 15 | 30.69 | 4.49 | 1.36 GiB | 616% | — |
| 11 | LIME vectors (wszystkie cechy w celu policzenia korelacji Spearmana oraz Top-K) | 242–284 | 2.24 s | 1.4% | 151 | 23.50 | 10.48 | 1.37 GiB | 549% | — |
| 12 | 5. Metryka stabilności wyjaśnień (Stability: powtarzalność dla R=10 uruchomień… | 285–290 | 1 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 13 | Identyfikacja cech ciągłych (pomijamy binarne flagi One-Hot 0/1 przy dodawaniu… | 291–305 | 557 ms | 0.3% | 34 | 0.55 | 0.98 | 1.57 GiB | 413% | — |
| 14 | Powtarzalność algorytmiczna (ten sam pakiet, różne random_state) | 306–314 | 1.62 s | 1.0% | 10 | 23.22 | 14.35 | 1.67 GiB | 1230% | — |
| 15 | Stabilność perturbacyjna (zaburzenie cech ciągłych N(0, 0.01*sigma)) | 315–381 | 11.27 s | 6.8% | 116 | 23.12 | 2.05 | 1.39 GiB | 224% | — |
| 16 | 6. Metryka wierności wyjaśnień (Faithfulness: test Feature Deletion / Masking w… | 382–384 | 0 ms | 0.0% | 1 | 0.00 | 0.00 | — | — | — |
| 17 | Poziom odniesienia (neutralizacja cechy ataku) = mediana/średnia ruchu normalne… | 385–404 | 738 ms | 0.4% | 196 | 5.22 | 7.07 | 1.38 GiB | 664% | — |
| 18 | Pobranie obliczonych wektorów SHAP i LIME dla danej obserwacji | 405–435 | 6.76 s | 4.1% | 196 | 48.92 | 7.24 | 1.37 GiB | 729% | — |
| 19 | Wykres podsumowujący stabilność (Jaccard Top-10) oraz wierność (Feature Deletio… | 436–469 | 446 ms | 0.3% | 1 | 0.45 | 1.01 | 1.43 GiB | 96% | — |

## Najbardziej czasochłonne linie (top 15)

| Linia | Kod | Czas | % | Wykonań | RAM szczyt | CPU śr. |
|---|---|---|---|---|---|---|
| 05_xai_metrics_and_feature_selection.py:114 | `m_mlp.fit(X_tr_mlp_k, y_train)` | 1 min 21.1 s | 49.1% | 6 | 1.33 GiB | 114% |
| 05_xai_metrics_and_feature_selection.py:51 | `mlp_model.fit(X_train_mlp, y_train)` | 23.07 s | 13.9% | 1 | 864 MiB | 134% |
| 05_xai_metrics_and_feature_selection.py:106 | `m_rf.fit(X_tr_k, y_train)` | 12.49 s | 7.6% | 6 | 1.42 GiB | 1366% |
| 05_xai_metrics_and_feature_selection.py:238 | `s_rf_raw = explainer_rf.shap_values(x_row_df, check_additivity=False)` | 6.58 s | 4.0% | 15 | 1.36 GiB | 615% |
| 05_xai_metrics_and_feature_selection.py:418 | `bucket.append(float(m_obj.predict_proba(df_masked)[0, 1]))` | 5.53 s | 3.3% | 540 | 1.37 GiB | 768% |
| 05_xai_metrics_and_feature_selection.py:320 | `s_raw_s = explainer_rf.shap_values(x_ref, check_additivity=False)` | 4.24 s | 2.6% | 10 | 1.36 GiB | 128% |
| 05_xai_metrics_and_feature_selection.py:333 | `s_raw_p = explainer_rf.shap_values(x_pert, check_additivity=False)` | 4.18 s | 2.5% | 10 | 1.36 GiB | 105% |
| 05_xai_metrics_and_feature_selection.py:98 | `m_xgb.fit(X_tr_k, y_train)` | 3.41 s | 2.1% | 6 | 1.26 GiB | 1226% |
| 05_xai_metrics_and_feature_selection.py:48 | `rf_model.fit(X_train, y_train)` | 2.76 s | 1.7% | 1 | 961 MiB | 1447% |
| 05_xai_metrics_and_feature_selection.py:17 | `import xgboost as xgb` | 1.80 s | 1.1% | 1 | 149 MiB | 88% |
| 05_xai_metrics_and_feature_selection.py:188 | `bg_mlp = shap.kmeans(X_train_mlp.sample(n=min(3000, len(X_train_mlp)),` | 1.46 s | 0.9% | 1 | 1.41 GiB | 340% |
| 05_xai_metrics_and_feature_selection.py:45 | `xgb_model.fit(X_train, y_train)` | 1.10 s | 0.7% | 1 | 731 MiB | 1417% |
| 05_xai_metrics_and_feature_selection.py:415 | `df_masked = pd.DataFrame([masked], columns=X_train.columns)` | 1.07 s | 0.6% | 540 | 1.37 GiB | 615% |
| 05_xai_metrics_and_feature_selection.py:243 | `l_xgb_exp = lime_tree.explain_instance(x_row_df.values[0], xgb_model.p` | 1.05 s | 0.6% | 15 | 1.37 GiB | 504% |
| 05_xai_metrics_and_feature_selection.py:313 | `l_seed = lime_weights_vector(l_tr.explain_instance(x_ref.values[0], xg` | 978 ms | 0.6% | 10 | 1.37 GiB | 1426% |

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

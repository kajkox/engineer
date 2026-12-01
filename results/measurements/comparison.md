# Zbiorcze porównanie pomiarów eksperymentów

| Eksperyment | Status | Czas (wall) | Czas CPU (drzewo) | Śr. rdzenie | Procesy (PID) | RAM szczyt | GPU szczyt | Najdłuższa sekcja |
|---|---|---|---|---|---|---|---|---|
| `01_baseline_and_global_xai` | ok | 8 min 53.3 s | 10 min 11.5 s | 1.15 | 2 | 1.02 GiB | - | 5b. Generowanie globalnego SHAP - Random Forest (TreeExplainer, N=1000) (7 min 56.1 s) |
| `02_local_xai_comparison` | ok | 1 min 36.5 s | 3 min 17.6 s | 2.05 | 3 | 1.22 GiB | - | 2c. Trening czystego modelu - MLP (Sieć neuronowa) (1 min 03.7 s) |
| `03_kfold_statistical_evaluation` | ok | 3 min 38.7 s | 10 min 53.3 s | 2.99 | 1 | 1.53 GiB | - | MLP (Multi-Layer Perceptron) (3 min 00.5 s) |
| `04_xai_scalability_benchmark` | ok | 10 min 39.2 s | 11 min 55.7 s | 1.12 | 2 | 993 MiB | - | 4b. Pomiar skalowalności SHAP - Random Forest (TreeExplainer) (9 min 44.4 s) |
| `05_xai_metrics_and_feature_selection` | ok | 8 min 48.8 s | 27 min 13.2 s | 3.09 | 2 | 1.94 GiB | - | Punkt odniesienia: losowy wybór K cech (średnia i odch. std. z R=5 losowań) (5 min 35.3 s) |
| `11_baseline_and_global_xai` | ok | 43.05 s | 2 min 00.7 s | 2.80 | 2 | 1.66 GiB | - | 6c. Trening bazowego modelu - MLP (Sieć neuronowa) (13.71 s) |
| `12_local_xai_comparison` | ok | 40.45 s | 1 min 59.4 s | 2.95 | 2 | 1.71 GiB | - | 6c. Trening czystego modelu - MLP (Sieć neuronowa) (13.73 s) |
| `13_kfold_statistical_evaluation` | ok | 1 min 59.7 s | 7 min 12.3 s | 3.61 | 1 | 1.46 GiB | - | 2c. Trening i predykcja - MLP (1 min 17.5 s) |

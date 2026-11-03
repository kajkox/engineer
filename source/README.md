# Skrypty wykorzystane w implementacji i ich cele oraz wyniki

## Skrypt 1 (01_baseline_and_global_xai.py)

### Cel eksperymentu

Uruchomienie modelu na surowych danych i odkrycie przez SHAP artefaktu sttl

### Wynik eksperymentu

Odkrycie artefaktu sttl, ponieważ ruch sieciowy został generowany syntetycznie, pakiety z wysokim ttl są z wysoką skutecznością oznaczane jako atak

## Skrypt 2 (02_local_xai_comparison.py)

### Cel eksperymentu

Usunięcie artefaktu, trening poprawionego modelu i wyciągnięcie konkretnego pakietu sieciowego w celu porównania decyzji LIME vs SHAP

### Wynik eksperymentu

Porównanie SHAP i Lime na pakiecie, który nie zawiera artefaktów przechylających wynik w jedną z dwóch stron (rodzina TTL)

## Skrypt 3 (kfold_statistical_evaluation.py)

### Cel eksperymentu

Ostateczna ocena skuteczności XGBoost vs Random Forest z użyciem walidacji krzyżowej i testu statystycznego.

### Wynik eksperymentu

Wykazanie, że Random Forest jest delikatnie skuteczniejszy, potwierdzenie wyniku testem statystycznym
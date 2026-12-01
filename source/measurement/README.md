# Pakiet pomiarowy `source/measurement`

Podsystem służący do profilowania czasu wykonania skryptów eksperymentalnych oraz zużycia zasobów sprzętowych (**CPU**, **RAM**, **GPU**, **dysk I/O**) bez konieczności modyfikowania kodu badanych skryptów.

## Zasada działania

1. **Podział skryptu na sekcje w locie (`sections.py`)**  
   Moduł `SectionMap` analizuje strumień tokenów pliku `.py` przed startem eksperymentu i wyznacza granice sekcji na podstawie bloków komentarzy całoliniowych (np. `# 1. Wczytanie danych...`, `# 3a. Trening modelu...`) lub jawnych znaczników `# %%` / `# @stage:`. Zmiana kolejności lub dopisanie nowego bloku kodu w skrypcie nie wymaga edycji modułu pomiarowego.

2. **Śledzenie linii kodu o niskim narzucie (`tracer.py`)**  
   W Pythonie 3.12+ wykorzystywany jest mechanizm `sys.monitoring` (`PEP 669`), który rejestruje zdarzenia `LINE` wyłącznie w obrębie badanego skryptu (starsze wersje Pythona korzystają z `sys.settrace`). Wywołania wewnętrzne bibliotek (`numpy`, `pandas`, `scikit-learn`, `xgboost`, `shap`) nie są instrumentowane, a czas spędzony w kodzie natywnym C/C++ jest zaliczany do linii skryptu, która wywołała daną funkcję. Linie wykonywane w ciasnych pętlach powyżej progu `100 000` razy są automatycznie odpinane ze śledzenia.

3. **Zewnętrzny proces próbnika i pamięć współdzielona (`sampler.py`, `_shared.py`)**  
   Próbnik zasobów uruchamiany jest jako osobny proces systemowy (`_sampler_main.py`), dzięki czemu operacje natywne trzymające blokadę GIL nie wstrzymują pobierania próbek, a zużycie pamięci samego próbnika nie obciąża wyników eksperymentu. Proces badany zapisuje numer aktualnie wykonywanej linii i etapu w 64-bajtowym buforze `multiprocessing.shared_memory`.

4. **Drzewo procesów i dokładny szczyt RAM (`sampler.py`, `gpu.py`)**  
   Próbnik monitoruje główny proces Pythona wraz ze wszystkimi procesami potomnymi (`psutil.Process.children(recursive=True)`), np. workerami `joblib`/`loky` używanymi przez `RandomForestClassifier(n_jobs=-1)`. Oprócz bieżącego `RSS` odczytywany jest systemowy rejestr *high-water mark* procesu (`peak_wset` w Windows / `VmHWM` w Linux), co pozwala wychwycić krótkie skoki alokacji pomiędzy kolejnymi próbkami. Obciążenie GPU odczytywane jest przez biblioteki `nvml.dll` / `libnvidia-ml.so` (NVIDIA) oraz liczniki wydajności Windows PDH (`pdh.dll`).

## Uruchamianie

Z katalogu głównego repozytorium:

```bash
# Pomiar pojedynczego skryptu (po dwucyfrowym prefiksie lub ścieżce do pliku):
python source/measure.py 01
python source/measure.py source/03_kfold_statistical_evaluation.py

# Pomiar wybranych skryptów (każdy uruchamiany w osobnym procesie Pythona):
python source/measure.py 01 02 03

# Pomiar wszystkich skryptów eksperymentalnych w source/ (z pominięciem 10_prepare_*):
python source/measure.py --all

# Uwzględnienie również skryptu przygotowania danych 10_prepare_cic_dataset.py:
python source/measure.py --all --include-prep

# Wygenerowanie zbiorczej tabeli porównawczej z zapisanych wcześniej przebiegów:
python source/measure.py --compare
```

Domyślnie `measure.py` przełącza `matplotlib` na backend bezokienkowy `Agg` i blokuje otwieranie okien `plt.show()`, aby oczekiwanie na zamknięcie wykresu nie zafałszowywało czasu wykonania sekcji (`plt.savefig` działa normalnie). Aby mimo to wyświetlać okna interaktywne, można dodać flagę `--show-plots`.

Najważniejsze opcje wiersza poleceń:
- `--interval 0.25` - okres próbkowania zasobów w sekundach,
- `--baseline 1.0` - czas pomiaru spoczynkowego tła systemu przed startem skryptu,
- `--gpu {auto,nvml,pdh,none}` - wybór backendu pomiaru karty graficznej,
- `--scope {script,project}` - śledzenie wyłącznie pliku głównego lub wszystkich modułów w katalogu projektu,
- `--no-resource-plot` - pominięcie generowania wykresu `resources.png`,
- `--quiet` - wyłączenie podsumowania w konsoli.

## Użycie bezpośrednio w kodzie Pythona (opcjonalne)

Poza uruchamianiem przez `measure.py` pakiet udostępnia dwa dodatkowe sposoby integracji:

1. **Automatyczny pomiar przy starcie skryptu:**
   ```python
   import measurement.auto
   ```
2. **Jawne oznaczanie własnych etapów lub pętli (`stage`):**
   ```python
   from measurement import stage

   with stage("Trening modelu"):
       model.fit(X_train, y_train)
   ```
   Jeśli skrypt zostanie uruchomiony bez aktywnego monitora (lub ze zmienną środowiskową `MEASUREMENT_DISABLE=1`), blok `with stage(...)` jest pustą operacją bez narzutu czasowego.

## Pliki wynikowe

Każdy przebieg zapisywany jest w osobnym katalogu `results/measurements/<nazwa_skryptu>/<RRRRMMDD-GGMMSS>/`:

| Plik | Opis zawartości |
| :--- | :--- |
| `report.md` | Raport w formacie Markdown: podsumowanie metryk, tabela procesów, tabela sekcji kodu, 15 najbardziej czasochłonnych linii oraz specyfikacja sprzętu i wersji pakietów. |
| `summary.json` | Pełny zapis pomiaru w formacie JSON. |
| `processes.csv` | Czas aktywności, czas CPU, RAM (średni i szczytowy), wątki, GPU i I/O dla każdego procesu (`PID`) w drzewie eksperymentu. |
| `sections.csv` | Czas wykonania i zużycie zasobów dla poszczególnych sekcji kodu wyznaczonych z komentarzy. |
| `lines.csv` | Zestawienie najbardziej czasochłonnych pojedynczych linii kodu skryptu. |
| `stages.csv` | Statystyki jawnych etapów `stage()` (liczba wywołań, suma, średnia, min/max), jeśli zostały użyte. |
| `timeseries.csv` | Przebieg czasowy wszystkich mierzonych wielkości próbka po próbce wraz z przypisaną linią i sekcją kodu. |
| `resources.png` | Wykres zużycia RAM, CPU i GPU w funkcji czasu z zaznaczonymi przedziałami sekcji kodu. |

Dodatkowo polecenie `--compare` (oraz uruchomienie wielu skryptów naraz) tworzy w `results/measurements/` zbiorcze pliki `comparison.md` i `comparison.csv`.

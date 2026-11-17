# Moduł pomiaru eksperymentów (`source/measurement`)

System pomiarowy zaprojektowany do badania czasu wykonania (z podziałem na procesy systemowe, sekcje kodu i linie) oraz zużycia zasobów sprzętowych (**RAM**, **CPU**, **GPU**, **I/O dysku**) przez skrypty eksperymentalne w katalogu `source/`.

---

## Kluczowe cechy i odporność na przyszłe zmiany kodu

1. **Zero sztywnych założeń o kodzie (`SectionMap` + `ScriptTracer`)**:
   - Podział na sekcje (etapy przetwarzania) jest wyznaczany **w chwili uruchomienia** bezpośrednio z aktualnego drzewa tokenów pliku `.py` na podstawie komentarzy całoliniowych (np. `# 1. Wczytanie...`, `# 2. Preprocesing...`) lub znaczników `# %%` / `# @stage:`.
   - Jeśli dodasz, usuniesz lub przesuniesz dowolny fragment kodu (np. dodasz macierze pomyłek, nowy model MLP czy nowy skrypt `04_...py`), system automatycznie rozpozna nowe sekcje, nowe linie i nowe pakiety.
2. **Podział na procesy systemowe (`processes.csv`) oraz etapy (`sections.csv`, `stages.csv`)**:
   - Próbnik śledzi całe **drzewo procesów eksperymentu** (`psutil.Process.children(recursive=True)`): proces główny Pythona oraz wszystkie procesy potomne (np. workery `loky`/`joblib` przy `RandomForestClassifier(n_jobs=-1)`).
   - Dla każdego procesu (PID) zapisywany jest czas aktywności (`wall_s`), czas CPU (`cpu_s`), średnie i szczytowe obciążenie CPU, średni i szczytowy RAM (z uwzględnieniem systemowego *high-water mark* `peak_wset`), szczytowe zużycie GPU oraz odczyt/zapis dysku.
3. **Próbnik w osobnym procesie + pamięć współdzielona (`StateBuffer`)**:
   - Próbnik zasobów działa jako osobny proces (`_sampler_main.py`), dzięki czemu długie operacje C/C++ trzymające GIL (w `xgboost`, `pandas`, `sklearn`, `shap`) nie blokują pobierania próbek, a narzut samego próbnika nie jest doliczany do CPU/RAM badanego eksperymentu.
   - Proces eksperymentu przekazuje aktualnie wykonywaną linię kodu i etap przez 64-bajtowy bufor `SharedMemory` (`_shared.py`).
4. **Niskonarzutowe śledzenie linii (`PEP 669 sys.monitoring` / `sys.settrace`)**:
   - Na Pythonie ≥ 3.12 używany jest natywny mechanizm `sys.monitoring` o niemal zerowym narzucie poza badanym skryptem.
   - Gorące linie (wykonywane np. `>= 100 000` razy w pętli lub lambdzie) są automatycznie przełączane na poziom wywołującego, by nie zawyżać czasu wykonania.
5. **Wielobackendowy pomiar GPU (`gpu.py`)**:
   - **NVML (`nvml.dll` / `libnvidia-ml.so`)** – natywny odczyt kart NVIDIA przez `ctypes` (bez konieczności instalacji zewnętrznych bibliotek).
   - **Windows PDH (`pdh.dll`)** – liczniki wydajności Windows (`GPU Engine`, `GPU Process Memory`, `GPU Adapter Memory`) działające dla kart NVIDIA, AMD oraz Intel i raportujące zużycie GPU **per proces (PID)**.

---

## Sposoby użycia

### 1. Uruchomienie bez modyfikacji skryptów (zalecane)

Z głównego katalogu repozytorium:

```powershell
# Pojedynczy skrypt (po prefiksie 2-cyfrowym lub pełnej ścieżce):
python source/measure.py 01
python source/measure.py source/03_kfold_statistical_evaluation.py

# Wybrane skrypty (każdy w osobnym, izolowanym procesie + tabela porównawcza):
python source/measure.py 01 02 03

# Wszystkie eksperymenty w katalogu source/ zaczynające się od 2 cyfr:
python source/measure.py --all

# Wygenerowanie tabeli porównawczej z dotychczasowych pomiarów:
python source/measure.py --compare
```

> **Uwaga:** Domyślnie `measure.py` wyłącza blokujące okna `plt.show()` (przełączając backend na bezokienkowy `Agg`), aby czas oczekiwania na zamknięcie okna przez użytkownika nie fałszował pomiaru czasu sekcji. Wszystkie wywołania `plt.savefig(...)` zapisują wykresy normalnie. Aby mimo to wyświetlać okna interaktywne, dodaj flagę `--show-plots`.

### 2. Automatyczny pomiar przez import w skrypcie

Na górze dowolnego skryptu możesz dodać jedną linijkę:

```python
import measurement.auto
```

Skrypt uruchomiony zwykłym `python source/01_baseline_and_global_xai.py` samoczynnie zmierzy swoje wykonanie i zapisze raport przy zakończeniu.

### 3. Jawne oznaczanie etapów w kodzie (`stage`)

Oprócz automatycznego podziału z komentarzy możesz opakować dowolny blok lub funkcję (np. pojedynczy model wewnątrz pętli K-Fold):

```python
from measurement import stage

with stage("Trening XGBoost"):
    model.fit(X_train, y_train)
```

Gdy skrypt jest uruchamiany bez pomiaru (`MEASUREMENT_DISABLE=1`), `with stage(...)` jest pustą operacją o zerowym koszcie.

---

## Generowane pliki wynikowe

Każdy przebieg zapisywany jest w katalogu `results/measurements/<nazwa_skryptu>/<YYYYMMDD-HHMMSS>/`:

| Plik | Zawartość |
| :--- | :--- |
| `report.md` | Pełny, czytelny raport w formacie Markdown (podsumowanie, tabela procesów, tabela sekcji kodu, top 15 linii, środowisko sprzętowe i wersje bibliotek). |
| `summary.json` | Kompletne dane pomiarowe w ustrukturyzowanym formacie JSON. |
| `processes.csv` | Czas trwania, CPU, RAM (średni i szczytowy), GPU, wątki i I/O w podziale na każdy proces (PID) w drzewie eksperymentu. |
| `sections.csv` | Czas trwania i zużycie zasobów dla każdej sekcji kodu wyznaczonej z komentarzy w skrypcie. |
| `lines.csv` | Najbardziej czasochłonne pojedyncze linie kodu skryptu wraz z przypisanym szczytowym RAM i średnim CPU. |
| `stages.csv` | Statystyki jawnych etapów `with stage("..."):` (liczba wywołań, suma, średnia, min/max, zasoby). |
| `timeseries.csv` | Przebieg czasowy wszystkich mierzonych parametrów (próbka po próbce, z przypisaną linią i sekcją kodu). |
| `resources.png` | Wykres przebiegu zużycia RAM, CPU i GPU w czasie z nałożonymi kolorowymi pasmami poszczególnych sekcji kodu. |

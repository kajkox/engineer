
from pathlib import Path
import random

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets"
OUTPUT_FILE = DATA_DIR / "sampled_dataset.csv"

# 1. Konfiguracja losowania 1% rekordów ze zbioru CIC-DDoS2019
FRACTION = 0.01
random.seed(18)

excluded_prefixes = ("unsw_nb15", "sampled_dataset")
csv_files = [
    p for p in sorted(DATA_DIR.glob("*.csv"))
    if not p.name.lower().startswith(excluded_prefixes)
]

if not csv_files:
    raise FileNotFoundError(f"Brak surowych plików CSV zbioru CIC-DDoS2019 w katalogu: {DATA_DIR}")

# 2. Strumieniowe próbkowanie plików źródłowych
sampled_dfs = []
print(f"Znaleziono {len(csv_files)} plików CSV do próbkowania ({FRACTION * 100:.1f}% wierszy)...")

for file_path in csv_files:
    print(f"Przetwarzanie: {file_path.name}...")
    try:
        df_chunk = pd.read_csv(
            file_path,
            skiprows=lambda i: i > 0 and random.random() > FRACTION,
            low_memory=False,
            on_bad_lines="skip",
        )
        sampled_dfs.append(df_chunk)
        print(f"  pobrano {len(df_chunk)} wierszy")
    except Exception as exc:
        print(f"  pominięto {file_path.name} z powodu błędu odczytu: {exc}")

# 3. Połączenie próbek i zapis do pliku wynikowego
final_df = pd.concat(sampled_dfs, ignore_index=True)
final_df.to_csv(OUTPUT_FILE, index=False)
print(f"\nZapisano zbiór badawczy: {OUTPUT_FILE} ({len(final_df)} rekordów)")

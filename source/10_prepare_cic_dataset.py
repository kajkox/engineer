import pandas as pd
import glob
import random
import os

# Ścieżka do folderu, w którym masz te wszystkie pliki ze screena
FOLDER_PATH = "C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets"

OUTPUT_FILE = "C:\\Users\\kajte\\Documents\\GitHub\\engineer\\datasets\\sampled_dataset.csv"

# Jaki procent danych chcemy wyciągnąć? (0.01 to 1%, co z 20GB da nam rozsądne ~200MB)
FRACTION = 0.01 
random.seed(18)

csv_files = sorted(glob.glob(os.path.join(FOLDER_PATH, "*.csv")))
sampled_dfs = []

print("Rozpoczynam próbkowanie potężnych plików (to może potrwać kilka minut)...")

for file in csv_files:
    file_name = os.path.basename(file)
    print(f"Przetwarzanie {file_name}...")
    
    # Magia pandas: funkcja lambda w skiprows decyduje, czy pominąć wiersz już w momencie czytania z dysku.
    # Zostawiamy wiersz 0 (nagłówek), a resztę losujemy z prawdopodobieństwem FRACTION.
    try:
        df_chunk = pd.read_csv(
            file, 
            skiprows=lambda i: i > 0 and random.random() > FRACTION,
            low_memory=False, # Zapobiega błędom typowania przy cięciu w locie
            on_bad_lines='skip' # Czasem CIC ma uszkodzone wiersze
        )
        sampled_dfs.append(df_chunk)
        print(f" -> Pobrano {len(df_chunk)} wierszy.")
    except Exception as e:
        print(f" -> Błąd przy {file_name}: {e}")

print("\nŁączenie w jeden główny zbiór badawczy...")
final_df = pd.concat(sampled_dfs, ignore_index=True)

# Zapisanie ostatecznego pliku (to na nim odpalisz Skrypty 1, 2 i 3)
final_df.to_csv(OUTPUT_FILE, index=False)
print(f"Gotowe! Utworzono plik: {OUTPUT_FILE} (Liczba rekordów: {len(final_df)})")
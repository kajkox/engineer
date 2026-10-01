import pandas as pd
import xgboost
from sklearn.pipeline import Pipeline
from category_encoders.target_encoder import TargetEncoder

# odczytywanie pliku, najlepiej uzwac copy relative path i dodawac "\\"
df1 = pd.read_csv("datasets\\UNSW_NB15\\UNSW_NB15_training-set.csv")

# info diagnostyczne o danych
print(df1.head())
print(df1.info())

print(df1["label"].value_counts())

# drugi plik dla testu
df2 = pd.read_csv("datasets\\UNSW_NB15\\UNSW_NB15_testing-set.csv")

print(df2.head())
print(df2.info())
print(df2["label"].value_counts())

# zeby bylo latwo uzywamy pipeline
# w pipeline uzywamy target encoder, jest to best practice, zeby zamienic dane kategoryczne na liczbowe

# estimators to zawsze jest array tupli w okreslonej kolejnosci
estimators = [
    ('encoder', TargetEncoder()),
    ('classifier', xgboost.XGBClassifier(random_state=67))
]

# tworzymy pipeline
pipeline = Pipeline(estimators)

print(pipeline)
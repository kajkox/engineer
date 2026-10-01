import pandas as pd
import xgboost
from sklearn.pipeline import Pipeline
from category_encoders.target_encoder import TargetEncoder
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer

# odczytywanie pliku, najlepiej uzwac copy relative path i dodawac "\\"
# df1 = pd.read_csv("datasets\\UNSW_NB15\\UNSW_NB15_training-set.csv")

# # info diagnostyczne o danych
# print(df1.head())
# print(df1.info())

# print(df1["label"].value_counts())

# # drugi plik dla testu
# df2 = pd.read_csv("datasets\\UNSW_NB15\\UNSW_NB15_testing-set.csv")

# print(df2.head())
# print(df2.info())
# print(df2["label"].value_counts())

# zeby bylo latwo uzywamy pipeline
# w pipeline uzywamy target encoder, jest to best practice, zeby zamienic dane kategoryczne na liczbowe

# estimators to zawsze jest array tupli w okreslonej kolejnosci
# estimators = [
#     ('encoder', TargetEncoder()),
#     ('classifier', xgboost.XGBClassifier(random_state=67))
# ]

# tworzymy pipeline
# pipeline = Pipeline(estimators)

# print(pipeline)





### --- faktycznie zaczynamy --- ###

# odczyt danych
train_read_df = pd.read_csv("datasets\\UNSW_NB15\\UNSW_NB15_training-set.csv")
test_read_df = pd.read_csv("datasets\\UNSW_NB15\\UNSW_NB15_testing-set.csv")

# czyszczenie danych
X_train = train_read_df.drop(columns=["label"])
y_train = train_read_df["label"]

X_test = test_read_df.drop(columns=["label"])
y_test = test_read_df["label"]

# tworzenie pipeline
estimators = [
    ("encoder", TargetEncoder()),
    ("classifier", xgboost.XGBClassifier(random_state=18))
]

pipeline = Pipeline(estimators)

# hyperparameter tuning
# generalnie to hiperparametrow jest w opor, wiec zeby wiedziec w ogole jakie wybrac, mozna uzyc tuningowania, do tego jest scikit-optimize

# search space to zbior wszystkich hiperparametrow, ktore chcemy zoptymalizowac
# syntax jest taki (poniewaz uzywamy pipeline), ze najpierw wpisujemy nazwe zmiennej klasyfikatora, a potem nazwe hiperparametru, np. classifier__n_estimators
# poniższe hiperparametry zostały wybrane z tutorialu, ale generalnie sa to parametry XGBoost
search_space = {
    "classifier__max_depth" : Integer(2, 8),
    "classifier__learning_rate" : Real(0.001, 1.0, prior="log-uniform"),
    "classifier__subsample" : Real(0.5, 1.0),
    "classifier__colsample_bytree" : Real(0.5, 1.0),
    "classifier__colsample_bylevel" : Real(0.5, 1.0),
    "classifier__colsample_bynode" : Real(0.5, 1.0),
    "classifier__reg_alpha" : Real(0.0, 10.0),
    "classifier__reg_lambda" : Real(0.0, 10.0),
    "classifier__gamma" : Real(0.0, 10.0)
}

# ruchamy optymalizacje
opt = BayesSearchCV(
    pipeline, # wczesniejszy pipeline, bo chcemy w teorii wszystkie parametry optymalizować
    search_space, # search space, czyli zbior hiperparametrow do optymalizacji
    cv=3, # cross validation, czyli ile razy dzielimy dane na train i test, w tym przypadku 3 razy, realistycznie mozna to dac na wiecej
    n_iter=10, # ile iteracji optymalizacji, czyli ile razy bedziemy probowac znalezc najlepsze parametry, w tym przypadku 10 razy, realistycznie mozna to dac na wiecej
    scoring="roc_auc", # scoring, czyli jak bedziemy oceniac jak dobre sa parametry, w tym przypadku uzywamy AUC, ale mozna tez uzyc accuracy, f1, precision, recall, itp.
    random_state=18 # random state, czyli ziarno losowosci, zeby wyniki byly powtarzalne
)

# mozna wkoncu trenowac
opt.fit(X_train, y_train)

# no i ruchamy ewaluacje
print(opt.best_estimator_)
print("---\n---")
print(opt.best_score_)
print("---\n---")
print(opt.score(X_test, y_test))
print("---\n---")
print(opt.predict(X_test))
print("---\n---")
print(opt.predict_proba(X_test))
print("---\n---")

# klasyfikator z xgb
from xgboost import XGBClassifier
# testowy zbior danych z sklearn
from sklearn.datasets import load_iris
# test train split bo dane load_iris nie maja podzialu na zbior testowy i treningowy
from sklearn.model_selection import train_test_split

# utworzenie danych i ich podział
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(data["data"], data["target"], test_size=0.2)

#instancja klasyfikatora
cls = XGBClassifier(n_estimators=2, max_depth=2, learning_rate=1, objective="binary:logistic")

# fitowanie
cls.fit(X_train, y_train)
# predykcja
preds = cls.predict(X_test)

print(preds)
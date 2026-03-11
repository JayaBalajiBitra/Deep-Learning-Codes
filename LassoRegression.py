#LASSO Regression(L1 Regularrization)

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso
from sklearn.metrics import accuracy_score
import numpy as np

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lasso = Lasso(alpha=0.01)

lasso.fit(X_train, y_train)

y_pred = lasso.predict(X_test)

y_pred = [1 if i >= 0.5 else 0 for i in y_pred]

accuracy = accuracy_score(y_test, y_pred)

print("Lasso Regression Accuracy:", accuracy * 100)
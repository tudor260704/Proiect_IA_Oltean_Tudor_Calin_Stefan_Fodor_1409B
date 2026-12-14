import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def pregateste_date_iris():
    iris = load_iris()

    # lungimea si latimea petalei
    X = iris.data[:, [2, 3]]
    y = iris.target

    # Versicolor si Virginica
    masca = np.isin(y, [1, 2])
    X = X[masca]
    y = np.where(y[masca] == 1, -1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=26, stratify=y
    )

    # standardizare pe train
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test

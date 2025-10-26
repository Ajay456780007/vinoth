import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

from Sub_Functions.Evaluate import main_est_parameters


def KNN(x_train, x_test, y_train, y_test,epochs):
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)

    model = KNeighborsClassifier(n_neighbors=5)

    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    metrics = main_est_parameters(y_test, y_pred)

    return metrics


# X = np.random.random(size=(100, 250, 250, 3))
# y = np.random.randint(0, 100, size=100)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
# metrics=KNN(x_train, x_test, y_train, y_test)
# print(metrics)

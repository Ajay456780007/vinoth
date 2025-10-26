from sklearn.model_selection import train_test_split
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
import numpy as np

from Sub_Functions.Evaluate import main_est_parameters


def DANN(x_train, x_test, y_train, y_test, epochs):
    x_train = x_train.reshape(x_train.shape[0], -1)
    x_test = x_test.reshape(x_test.shape[0], -1)
    num_classes = len(np.unique(y_train))
    model = Sequential()
    model.add(Dense(256, input_dim=x_train.shape[1], activation='relu'))
    model.add(Dense(128, activation='relu'))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, validation_data=(x_test, y_test))
    y_pred = model.predict(x_test)
    y_pred = np.argmax(y_pred, axis=1)
    metrics= main_est_parameters(y_test, y_pred)
    return metrics

#
# X = np.random.random(size=(100, 250, 250, 3))
# y = np.random.randint(0, 10, size=100)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
# metrics = DANN(x_train, x_test, y_train, y_test, epochs=1)
# print(metrics)

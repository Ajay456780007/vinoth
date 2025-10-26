import numpy as np
from keras import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split

from Sub_Functions.Evaluate import main_est_parameters


def CNN(x_train, x_test, y_train, y_test, epochs):
    classes = len(np.unique(y_train))
    # y_train = to_categorical(y_train,num_classes=len(np.unique(y_train)))
    model = Sequential()
    model.add(Conv2D(32, 3, padding="same", input_shape=(50, 50, 5)))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(64, 3, padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, 3, padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(256, 3, padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(512, 3, padding="same"))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Flatten())
    model.add(Dense(128, activation="relu"))
    model.add(Dense(classes, activation="softmax"))
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x_train, y_train, epochs=epochs, validation_data=(x_test, y_test))

    pred = model.predict(x_test)
    pred = np.argmax(pred, axis=1)
    # y_test = np.argmax(y_test, axis=1)
    metrics = main_est_parameters(y_test, pred)
    return metrics


# X = np.random.random(size=(100, 250, 250, 3))
# y = np.random.randint(0, 10, size=100)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
# metrics = CNN(x_train, x_test, y_train, y_test,epochs=1)
# print(metrics)

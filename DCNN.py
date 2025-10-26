from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.models import Model
import numpy as np
from Sub_Functions.Evaluate import main_est_parameters


# from Sub_Functions.Load_data import Load_data2, train_test_splitter


def build_model(num_classes, input_shape=(50, 50, 5)):
    inputs = layers.Input(shape=input_shape)

    # Convolutional layers
    x = layers.Conv2D(10, (3, 3), activation='relu', padding='same')(inputs)  # Conv 1 (3x3x10)
    x = layers.Conv2D(10, (3, 3), activation='relu', padding='same')(x)  # Conv 2 (3x3x10)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # MaxPool 1

    x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(x)  # Conv 3 (3x3x8)
    x = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(x)  # Conv 4 (3x3x8)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)  # MaxPool 2

    # Localization network (additional convolutional layers)
    loc = layers.Conv2D(8, (3, 3), activation='relu', padding='same')(x)  # Conv 5 (3x3x8)
    loc = layers.MaxPooling2D(pool_size=(2, 2))(loc)  # MaxPool 3
    loc = layers.Flatten()(loc)  # Flatten
    loc = layers.Dense(32, activation='relu')(loc)  # FC (90-to-32)
    loc = layers.Dense(1, activation='linear')(loc)  # Linear

    # Merge output with the original CNN path
    x = layers.Dropout(0.5)(x)  # Dropout
    x = layers.Flatten()(x)  # Flatten the convolution output
    x = layers.Dense(50, activation='relu')(x)  # FC (810-to-50)
    x = layers.Dense(num_classes, activation='softmax')(x)  # Softmax (7 classes)

    # Final model
    model = Model(inputs=inputs, outputs=x)

    # Compile the model
    model.compile(optimizer='adam', loss="sparse_categorical_crossentropy", metrics=['accuracy'])

    return model


def AA_DCN(x_train, x_test, y_train, y_test, epochs):
    num_classes = len(np.unique(y_train))
    model = build_model(num_classes)
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, validation_split=0.2)
    y_pred = model.predict(x_test)
    y_pred = np.argmax(y_pred, axis=1)

    metrics = main_est_parameters(y_test, y_pred)
    return metrics


# X = np.random.random(size=(100, 250, 250, 3))
# y = np.random.randint(0, 10, size=100)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
# metrics = AA_DCN(x_train, x_test, y_train, y_test, epochs=1)
# print(metrics)
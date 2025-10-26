import tensorflow as tf
from sklearn.model_selection import train_test_split
from keras import layers, models
from Sub_Functions.Evaluate import main_est_parameters
import numpy as np


# from Sub_Functions.Load_data import train_test_splitter


def build_autoencoder(num_classes, input_shape=(50, 50, 5)):
    input_img = layers.Input(shape=input_shape)
    # num_classes = len(np.unique(y_train))
    # ---------- ENCODER ----------
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(input_img)  # 64x64x64
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)  # 32x32x64

    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)  # 32x32x128
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)  # 16x16x128

    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)  # 16x16x256
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)  # 8x8x256

    x = layers.Flatten()(x)
    x = layers.Dense(2048, activation='relu')(x)
    x = layers.Dense(8 * 8 * 256, activation='relu')(x)
    x = layers.Reshape((8, 8, 256))(x)

    x = layers.Conv2DTranspose(128, (3, 3), strides=2, padding='same', activation='relu')(x)  # 16x16x128
    x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(64, (3, 3), strides=2, padding='same', activation='relu')(x)  # 32x32x64
    x = layers.BatchNormalization()(x)

    x = layers.Conv2DTranspose(3, (3, 3), strides=2, padding='same', activation='sigmoid')(x)  # 64x64x3

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dense(num_classes, activation='softmax')(x)

    # Model
    autoencoder = models.Model(inputs=input_img, outputs=x)
    return autoencoder


def AE(x_train, x_test, y_train, y_test, epochs):
    num_classes = len(np.unique(y_train))
    model = build_autoencoder(num_classes)
    # x_train = np.array(x_train)
    # x_test = np.array(x_test)
    # print(x_train.shape)  # should be (N, 50, 50, 3)
    # print(x_test.shape)  # should be (N, 50, 50, 3)

    # Then resize
    # x_train_resized = tf.image.resize(x_train, [64, 64]).numpy()
    # x_test_resized = tf.image.resize(x_test, [64, 64]).numpy()
    # model.fit(x_train, y_train, epochs=epochs, batch_size=32, validation_split=0.2)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')
    model.fit(x_train, y_train, epochs=epochs, batch_size=32, validation_split=0.2)

    y_pred = model.predict(x_test)
    y_pred = np.argmax(y_pred, axis=1)
    metrics = main_est_parameters(y_test, y_pred)
    return metrics


# X = np.random.random(size=(100, 50, 50, 3))
# y = np.random.randint(0, 10, size=100)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
# metrics = AE(x_train, x_test, y_train, y_test, epochs=1)
# print(metrics)

import numpy as np
from keras import Model
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import VGG16
from keras.layers import Flatten, Dense
from sklearn.neighbors import KNeighborsClassifier
from tensorflow.image import resize
from tensorflow.keras.applications.vgg16 import preprocess_input
from Sub_Functions.Evaluate import main_est_parameters


def VGG16_KNN(x_train, x_test, y_train, y_test, epochs):
    # === Keep only first 3 channels ===
    x_train = x_train[:, :, :, :3]
    x_test = x_test[:, :, :, :3]

    # === Resize to (224,224) for VGG16 ===
    x_train = np.array([resize(img, (224, 224)).numpy() for img in x_train])
    x_test = np.array([resize(img, (224, 224)).numpy() for img in x_test])

    # === Preprocess for VGG16 ===
    x_train = preprocess_input(x_train)
    x_test = preprocess_input(x_test)

    # === Get correct tuple for input shape ===
    input_shape = tuple(x_train.shape[1:])  # Ensures it's (224, 224, 3)

    print("✅ Input shape being passed to VGG16:", input_shape, type(input_shape))

    # === Build feature extractor ===
    model = VGG16(include_top=False, weights="imagenet", input_shape=input_shape)
    for layer in model.layers:
        layer.trainable = False

    # === Add simple head for feature extraction ===
    x = Flatten()(model.output)
    x = Dense(512, activation="relu")(x)
    model2 = Model(inputs=model.input, outputs=x)

    # === Extract features ===
    x_train_p = model2.predict(x_train, verbose=1)
    x_test_p = model2.predict(x_test, verbose=1)

    # === KNN classification ===
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(x_train_p, y_train)
    y_pred = knn.predict(x_test_p)

    # === Evaluate metrics ===
    metrics = main_est_parameters(y_test, y_pred)
    return metrics



# X = np.random.random(size=(100, 250, 250, 3))
# y = np.random.randint(0, 10, size=100)
# x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
# metrics = VGG16_KNN(x_train, x_test, y_train, y_test, epochs=1)
# print(metrics)

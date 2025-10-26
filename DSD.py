from keras.applications import VGG16
from keras import Model
import cv2
import numpy as np
from keras.applications.vgg16 import preprocess_input
from termcolor import cprint

# loading the pretrained vgg16 model
model = VGG16(include_top=False, weights="imagenet")
# Getting the feature from the layer 1 of the vgg16 model
model2 = Model(inputs=model.inputs, outputs=model.layers[3].output)


def Deep_Statistical_Descriptor(img):
    # Reading the image
    img = cv2.imread(img)
    cprint("Extracting Deep Statistical Descriptor ..", "yellow")
    # resixing the image to 224x224 to match the input size of the vgg16 model
    img = cv2.resize(img, dsize=(224, 224))
    # Extracting height, width and channel of the image
    height, width, _ = img.shape
    # Expanding the dimension of the image to match the input size of the vgg16 model
    out = np.expand_dims(img, axis=0)
    # preprovessing the image
    tensor = preprocess_input(out)
    # Extracting the feature from the vgg16 model
    vgg_feature = model2.predict(tensor)
    # Squeezing the feature to remove the extra dimension
    img = np.squeeze(vgg_feature)
    # if len(img.shape)==3:
    #     img= cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    # height = img.shape[0]
    # width= img.shape[1]
    img = img[:, :, 1]
    final = np.zeros((height - 2, width - 2), dtype=np.float32)
    padded = np.pad(img, pad_width=1, mode='constant', constant_values=0)

    for i in range(height - 2):
        for j in range(width - 2):
            patch = padded[i:i + 3, j:j + 3]
            # Extracting mean
            mean = np.mean(patch)
            # Extracting standard deviation
            std = np.std(patch)
            # Extracting median
            median = np.median(patch)
            # Extracting variance
            variance = np.var(patch)
            # Averaging all the features
            all_feat = (mean + std + median + variance) / 4
            # Adding the feature to the final image
            final[i, j] = all_feat
    final = cv2.resize(final, dsize=(50, 50))
    return final

import matplotlib.pyplot as plt
#
final1 = Deep_Statistical_Descriptor("../Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/aidai/0_0_0.jpg")
print(final1.shape)
plt.imshow(final1)
plt.show()

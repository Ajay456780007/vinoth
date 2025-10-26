from keras.applications import ResNet101
from keras import Model
import cv2
import numpy as np
from keras.applications.resnet import preprocess_input

model = ResNet101(include_top=False, weights="imagenet")

model = Model(inputs=model.inputs, outputs=model.layers[2].output)


def Deep_Statistical_Descriptor(img):
    img = cv2.imread(img)
    img = cv2.resize(img, dsize=(224, 224))
    height, width, _ = img.shape
    out = np.expand_dims(img, axis=0)
    tensor = preprocess_input(out)
    resnet_feat = model.predict(tensor)
    img = np.squeeze(resnet_feat)
    # if len(img.shape)==3:
    #     img= cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    # height = img.shape[0]
    # width= img.shape[1]
    img = img[:, :, 7]
    # final = np.zeros((height - 2, width - 2), dtype=np.float32)
    # for i in range(height - 2):
    #     for j in range(width - 2):
    #         patch = img[i:i + 3, j:j + 3]
    #         mean = np.mean(patch)
    #         std = np.std(patch)
    #         median = np.median(patch)
    #         variance = np.var(patch)
    #
    #         all_feat = (mean + std + median + variance) / 4
    #         final[i, j] = all_feat

    return img


import matplotlib.pyplot as plt

final = Deep_Statistical_Descriptor("../Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/aidai/0_0_0.jpg")
plt.imshow(final,cmap="gray")
plt.show()

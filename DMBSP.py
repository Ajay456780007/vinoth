from matplotlib import pyplot as plt
from termcolor import cprint

from Sub_Functions.Structural_pattern import StructuralPattern
from keras.applications import ResNet101
from keras.applications.resnet import preprocess_input
from keras import Model
import numpy as np
import cv2

# loading the ResNet101 model
model = ResNet101(include_top=False, weights="imagenet")
# Extracting features from the layer 1
feat_1 = Model(inputs=model.input, outputs=model.layers[1].output)
# Extracting features from the layer 2
feat2 = Model(inputs=model.input, outputs=model.layers[2].output)
# Extracting features from the layer 3
feat3 = Model(inputs=model.input, outputs=model.layers[3].output)

# print("hello")


def Deep_Multilevel_Batch_based_SP(img):
    # Reading the image
    cprint("Extracting Deep Multilevel Batch based Structural Pattern ..", "yellow")
    # img = cv2.imread(img)
    # Resizing the image to fit the model input size
    img = cv2.resize(img, dsize=(224, 224))
    # Expanding the dimensions of the image
    img = np.expand_dims(img, axis=0)
    # Preprocessing the image
    img = preprocess_input(img)
    # predicting features from the layer 1
    feature1 = feat_1.predict(img)
    # predicting features from the layer 2
    feature2 = feat2.predict(img)
    # predicting features from the layer 3
    feature3 = feat3.predict(img)
    # Squeezing the output to remove the extra dimension
    output1 = np.squeeze(feature1)
    output2 = np.squeeze(feature2)
    output3 = np.squeeze(feature3)
    # Extracting channel 2 from the output
    channel1 = output1[:, :, 2]
    channel2 = output2[:, :, 2]
    channel3 = output3[:, :, 2]
    # RESING THE LAYER 1 OUTPUT TO 112x112 TO MATCH THE OTHER LAYERS
    resized_channel1 = np.resize(channel1, (112, 112))
    # TAKING AVERAGE OF ALL THREE LAYERS OUTPUTS
    mean_image = np.mean([resized_channel1, channel2, channel3], axis=0)
    # EXTRACTING HEIGHT AND WIDTH TO USE IN THE LOOP
    height, width = mean_image.shape[0], mean_image.shape[1]

    # print("jkhj")
    # LOOPING OVER THE IMAGE PIXELS
    padded = np.pad(mean_image, pad_width=1, mode='constant', constant_values=0)
    for i in range(height - 2):
        for j in range(width - 2):
            # TAKING A 8x8 BATCH OF PIXELS
            batch = padded[i:i + 8, j:j + 8]
            # CREATING A STRUCTURAL PATTERN OBJECT
            sp = StructuralPattern(batch)
            # GETTING THE STRUCTURAL PATTERN
            out = sp.get_structural_pattern()
            # RESIZING THE STRUCTURAL PATTERN TO 250x250
            final_out = cv2.resize(out, dsize=(50, 50))
            # return the final output image
            return final_out


# final_out = Deep_Multilevel_Batch_based_SP("../Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/aidai/0_0_0.jpg")
# print(final_out.shape)
# plt.imshow(final_out)
# plt.show()

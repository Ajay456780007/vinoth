import numpy as np
import pandas as pd
import os
import cv2
from Feature_Extraction.ROI_Extraction import ROI_Extraction
from Feature_Extraction.DSD import Deep_Statistical_Descriptor
from Feature_Extraction.DMBSP import Deep_Multilevel_Batch_based_SP
from Feature_Extraction.FLBF import extract_facial_landmarks


def preprocessing(img):
    bilateral_filtered_image = cv2.bilateralFilter(img, d=15, sigmaColor=75, sigmaSpace=75)
    resized_image = cv2.resize(bilateral_filtered_image, (50, 50))
    return resized_image


def Feature_Extraction(img):
    feature1, out1 = extract_facial_landmarks(img)
    feature2 = Deep_Statistical_Descriptor(img)
    feature3 = Deep_Multilevel_Batch_based_SP(img)
    feature2 = feature2[:, :, np.newaxis]
    feature3 = feature3[:, :, np.newaxis]
    feature = np.concatenate((feature1, feature2, feature3), axis=2)
    return feature


def Read_data(DB):
    if DB == "AFDB":
        Folder_path = "Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/"
        classes = os.listdir(Folder_path)
        feat = []
        label = []
        for i in range(len(classes)):
            class_path = os.path.join(Folder_path, classes[i])
            images = os.listdir(class_path)

            for j in range(len(images)):
                print("Currently processing folder:", classes[i])
                image_path = os.path.join(class_path, images[j])
                img = cv2.imread(image_path)
                out = preprocessing(img)
                ROI = ROI_Extraction(out)
                feature = Feature_Extraction(ROI)
                feat.append(feature)
                label.append(classes[i])

        feat = np.array(feat)
        label = np.array(label)
        os.makedirs("data_loader/AFDB/", exist_ok=True)
        np.save("data_loader/AFDB/features.npy", feat)
        np.save("data_loader/AFDB/labels.npy", label)
        print("Features and labels saved in data_loader/AFDB/")

        if DB == "LFW":
            Folder_path = "Dataset/LFW_Dataset/"
            classes = os.listdir(Folder_path)
            feat = []
            label = []

            for i in range(len(classes)):
                class_path = os.path.join(Folder_path, classes[i])
                images = os.listdir(class_path)

                for j in range(len(images)):
                    print("Currently processing folder:", classes[i])
                    image_path = os.path.join(class_path, images[j])
                    img = cv2.imread(image_path)
                    out = preprocessing(img)
                    ROI = ROI_Extraction(out)
                    feature = Feature_Extraction(ROI)
                    feat.append(feature)
                    label.append(classes[i])

            feat = np.array(feat)
            label = np.array(label)
            os.makedirs("data_loader/LFW/", exist_ok=True)
            np.save("data_loader/LFW/features.npy", feat)
            np.save("data_loader/LFW/labels.npy", label)
            print("Features and labels saved in data_loader/LFW/")


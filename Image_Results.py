import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import random

# Import your existing feature extraction functions here
# from Feature_Extraction.ROI_Extraction import ROI_Extraction
# from Feature_Extraction.FLBF import extract_facial_landmarks
from Sub_Functions.Structural_pattern import StructuralPattern


# from keras.applications import ResNet50
# from tensorflow.keras.models import Model


def facial_landmark_features(img):
    img = cv2.resize(img, (250, 250))
    return extract_facial_landmarks(img)


def Deep_Structural_Pattern(img):
    img = cv2.resize(img, (250, 250))
    SP = StructuralPattern(img)
    final_out = SP.get_structural_pattern()
    final_out = cv2.resize(final_out, (250, 250))
    return final_out


import cv2
import mediapipe as mp
import numpy as np
from matplotlib import pyplot as plt
from termcolor import cprint


def extract_facial_landmarks(image, display=False):
    cprint("Extracting facial landmarks...", "green")
    """
    Extracts and visualizes facial landmarks using MediaPipe Face Mesh.

    Args:
        image_path (str): Path to cropped face image (ROI).
        save_path (str, optional): Path to save the landmark visualization.
        display (bool): If True, shows the output image.

    Returns:
        tuple: (landmark_image, landmarks)
            - landmark_image: image with landmarks drawn
            - landmarks: list of (x, y) pixel coordinates for each landmark
    """
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True,
                                      max_num_faces=1,
                                      refine_landmarks=True,
                                      min_detection_confidence=0.5)

    h, w, _ = image.shape

    # Convert to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)

    # Initialize output
    landmarks = []
    annotated_image = image.copy()

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            for lm in face_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                landmarks.append((x, y))
                cv2.circle(annotated_image, (x, y), 1, (0, 255, 0), -1)

    annotated_image = cv2.resize(annotated_image, (250, 250))
    annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
    return annotated_image


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def bilateral_filter(img):
    bilateral_filtered_image = cv2.bilateralFilter(img, d=15, sigmaColor=75, sigmaSpace=75)
    resized_image = cv2.resize(bilateral_filtered_image, (250, 250))
    return resized_image


def Deep_Statistical_Descriptor(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (224, 224))
    height, width = img.shape
    padded = np.pad(img, pad_width=1, mode='constant', constant_values=0)
    final = np.zeros((height, width), dtype=np.float32)
    for i in range(height):
        for j in range(width):
            patch = padded[i:i + 3, j:j + 3]
            mean = np.mean(patch)
            std = np.std(patch)
            median = np.median(patch)
            variance = np.var(patch)
            final[i, j] = (mean + std + median + variance) / 4
    final = cv2.resize(final, (250, 250))

    return final

import cv2
from matplotlib import pyplot as plt


def ROI_Extraction(image, margin=20, resize_dim=(224, 224)):
    h, w, _ = image.shape

    # Load OpenCV's pre-trained Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    # Convert to grayscale as required by Haar Cascades
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    if len(faces) > 0:
        # Take the first detected face
        x, y, w_face, h_face = faces[0]

        # Add margin and clip bounding box
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(image.shape[1], x + w_face + margin)
        y2 = min(image.shape[0], y + h_face + margin)

        # Crop face region
        face_roi = image[y1:y2, x1:x2]
    else:
        # Fallback crop if no face detected
        x1, y1 = 10, 10
        x2, y2 = w - 10, h - 10
        face_roi = image[y1:y2, x1:x2]

    # Resize for uniformity
    face_roi = cv2.resize(face_roi, resize_dim)
    face_roi = cv2.resize(face_roi, (250, 250))  # Additional resizing if needed
    face_roi = cv2.cvtColor(face_roi,cv2.COLOR_BGR2RGB)

    return face_roi


def save_gray_image(img, path):
    plt.imsave(path, img, cmap='gray')


def process_and_save(img_path, out_folder):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read {img_path}")
        return
    img_resized = cv2.resize(img, (250, 250))
    cv2.imwrite(os.path.join(out_folder, "Original.jpg"), img_resized)
    median_img = bilateral_filter(img)
    median_resized = cv2.resize(median_img, (250, 250))
    cv2.imwrite(os.path.join(out_folder, "Bilateral_filter.jpg"), median_resized)
    dcbp_img = facial_landmark_features(img)
    plt.imsave(os.path.join(out_folder, "facial landmark features.jpg"), dcbp_img, cmap='gray')
    dsp_img = Deep_Structural_Pattern(img)
    plt.imsave(os.path.join(out_folder, "Deep multilevel Structural Pattern.jpg"), dsp_img, cmap='gray')
    resnet_img = Deep_Statistical_Descriptor(img_path)
    plt.imsave(os.path.join(out_folder, "Deep_Statistical_Descriptor.jpg"), resnet_img, cmap="gray")
    deep_pixel_flow_map = ROI_Extraction(img)
    plt.imsave(os.path.join(out_folder, "ROI_Extraction.jpg"), deep_pixel_flow_map, cmap='gray')


def process_dataset(db_root, results_root):
    # List all subfolders (classes) in the dataset
    all_folders = [f for f in os.listdir(db_root) if os.path.isdir(os.path.join(db_root, f))]
    # Randomly select 10 folders
    chosen_folders = random.sample(all_folders, min(10, len(all_folders)))
    for idx, class_name in enumerate(chosen_folders, 1):
        class_path = os.path.join(db_root, class_name)
        # List all images in the class folder
        image_names = [img for img in os.listdir(class_path) if img.lower().endswith(('png', 'jpg', 'jpeg'))]
        if not image_names:
            print(f"No images in {class_path}")
            continue
        first_img = image_names[0]
        out_folder = os.path.join(results_root, f"sample{idx}")
        ensure_dir(out_folder)
        img_path = os.path.join(class_path, first_img)
        process_and_save(img_path, out_folder)


if __name__ == "__main__":
    datasets = {
        "AFDB": "Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset",
        "LFW": "Dataset/LFW_Dataset/lfw_train"
    }
    for db_name, db_path in datasets.items():
        out_root = os.path.join("Image_Results", db_name)
        ensure_dir(out_root)
        process_dataset(db_path, out_root)

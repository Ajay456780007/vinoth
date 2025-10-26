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

    annotated_image = cv2.resize(annotated_image, (50, 50))
    annotated_image = cv2.cvtColor(annotated_image,cv2.COLOR_BGR2RGB)
    return annotated_image


# Assuming 'cropped_face.jpg' is your ROI image from the previous step
# landmark_img, points = extract_facial_landmarks(
#     "../Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/baijingting/0_0_9.jpg")
#
# print(f"Number of landmarks detected: {len(points)}")

# img = cv2.imread("../Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/aidai/0_0_0.jpg")
# landmark_img, points = extract_facial_landmarks(img)
#
# plt.subplot(121)
# img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# plt.imshow(img)
# plt.subplot(122)
# landmark_img = cv2.cvtColor(landmark_img, cv2.COLOR_BGR2RGB)
# plt.imshow(landmark_img)
# print("The shape of landmark_img is:", landmark_img.shape)
# # plt.subplot(133)
# # plt.imshow(points)
# plt.show()

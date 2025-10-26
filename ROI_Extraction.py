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
    face_roi = cv2.resize(face_roi, (50, 50))  # Additional resizing if needed
    face_roi = cv2.cvtColor(face_roi,cv2.COLOR_BGR2RGB)

    return face_roi


# Example usage
# img = cv2.imread("../Dataset/AFDB_masked_face_dataset/AFDB_masked_face_dataset/aidai/0_0_0.jpg")
# out = ROI_Extraction(img)
# print(out.shape)
# plt.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
# plt.show()

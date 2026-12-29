
import cv2
from PIL import Image
from transformers import pipeline

MODEL_NAME = "Hemg/Deepfake-Detection"

_classifier = None


def load_classifier():
    global _classifier

    if _classifier is None:
        print("Loading deepfake classification model...")

        _classifier = pipeline(
            "image-classification",
            model=MODEL_NAME,
            device=-1
        )

    return _classifier


def classify_face(face_bgr):

    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("Invalid face image provided.")

    # Convert OpenCV BGR image to RGB
    face_rgb = cv2.cvtColor(
        face_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Convert NumPy array to PIL image
    face_image = Image.fromarray(face_rgb)

    # Load classifier and predict
    detector = load_classifier()

    results = detector(face_image)

    return results


import cv2
from utils.face_detection import detect_faces

# Read a test image
image = cv2.imread("mbappe.png")

if image is None:
    print("Error: Could not load mbappe.png")
else:
    # Detect faces
    annotated_image, face_crops = detect_faces(image)

    print("Number of faces detected:", len(face_crops))

    # Save the image with bounding boxes
    cv2.imwrite("detected_faces.jpg", annotated_image)

    # Save individual face crops
    for i, face in enumerate(face_crops):
        cv2.imwrite(f"face_{i + 1}.jpg", face)

    print("Detection completed!")

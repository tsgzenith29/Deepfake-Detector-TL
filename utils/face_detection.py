
import cv2
import mediapipe as mp


def detect_faces(image):
    """
    Detect faces in an image using MediaPipe.
    Returns an annotated image and extracted face crops.
    """

    # Load the pretrained face detection model
    model_path = "models/blaze_face_full_range.tflite"

    # Create the Face Detector
    BaseOptions = mp.tasks.BaseOptions
    FaceDetector = mp.tasks.vision.FaceDetector
    FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.IMAGE,
        min_detection_confidence=0.5
    )

    # Convert BGR image to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert image into MediaPipe format
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    # Detect faces
    with FaceDetector.create_from_options(options) as detector:
        results = detector.detect(mp_image)

    # Copy image for drawing rectangles
    annotated_image = image.copy()
    face_crops = []

    # Process each detected face
    for detection in results.detections:

        bbox = detection.bounding_box

        x = bbox.origin_x
        y = bbox.origin_y
        width = bbox.width
        height = bbox.height

        # Keep coordinates inside image boundaries
        h, w = image.shape[:2]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + width)
        y2 = min(h, y + height)

        # Draw rectangle around the face
        cv2.rectangle(
            annotated_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Extract the face
        face_crop = image[y1:y2, x1:x2]

        if face_crop.size > 0:
            face_crops.append(face_crop)

    return annotated_image, face_crops

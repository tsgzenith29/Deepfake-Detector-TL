
import streamlit as st
import cv2
import numpy as np
import tempfile
import os

from utils.face_detection import detect_faces
from utils.video_processing import extract_frames
from utils.deepfake_classifier import classify_face


# Page configuration
st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🕵️",
    layout="centered"
)


# Application title
st.title("🕵️ Deepfake Detector")

st.write(
    "Upload an image or video to analyze whether "
    "the content is Real or AI-Manipulated."
)


# Upload section
st.subheader("Upload your media")

uploaded_file = st.file_uploader(
    "Choose an image or video",
    type=["jpg", "jpeg", "png", "mp4", "mov"]
)


# Process uploaded file
if uploaded_file is not None:

    st.success("File uploaded successfully!")

    # IMAGE PROCESSING
    if uploaded_file.type.startswith("image"):

        # Read uploaded image
        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if image is None:
            st.error("Could not read the uploaded image.")

        else:
            # Detect faces
            annotated_image, face_crops = detect_faces(image)

            # Display original image
            st.subheader("Uploaded Image")

            st.image(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                caption="Original Image",
                use_container_width=True
            )

            # Display face detection result
            st.subheader("Face Detection Result")

            st.image(
                cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB),
                caption="Detected Faces",
                use_container_width=True
            )

            st.write(
                "Number of faces detected:",
                len(face_crops)
            )

            # Face classification
            if len(face_crops) > 0:

                st.subheader("Deepfake Classification Results")

                for i, face in enumerate(face_crops):

                    st.write(f"### Face {i + 1}")

                    # Display extracted face
                    st.image(
                        cv2.cvtColor(face, cv2.COLOR_BGR2RGB),
                        caption=f"Extracted Face {i + 1}",
                        use_container_width=True
                    )

                    # Classify face
                    with st.spinner(
                        f"Analyzing Face {i + 1}..."
                    ):
                        results = classify_face(face)

                    # Get highest-scoring prediction
                    prediction = max(
                        results,
                        key=lambda result: result["score"]
                    )

                    st.write(
                        "Prediction:",
                        prediction["label"]
                    )

                    st.write(
                        "Model score:",
                        f"{prediction['score'] * 100:.2f}%"
                    )

            else:
                st.warning("No faces detected in this image.")

    # VIDEO PROCESSING
    elif uploaded_file.type.startswith("video"):

        st.subheader("Uploaded Video")

        st.video(uploaded_file)

        # Read uploaded video
        video_bytes = uploaded_file.getvalue()

        video_extension = os.path.splitext(
            uploaded_file.name
        )[1]

        # Save video temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=video_extension
        ) as temp_video:

            temp_video.write(video_bytes)
            temp_video_path = temp_video.name

        # Extract frames
        try:
            frames = extract_frames(temp_video_path)

        finally:
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)

        st.write("Total frames extracted:", len(frames))

        # Detect and classify faces in extracted frames
        if len(frames) > 0:

            st.subheader("Video Frame Analysis")

            for i, frame in enumerate(frames):

                annotated_frame, face_crops = detect_faces(frame)

                st.write(f"### Frame {i + 1}")

                st.write(
                    "Faces detected:",
                    len(face_crops)
                )

                st.image(
                    cv2.cvtColor(
                        annotated_frame,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption=f"Frame {i + 1} - Face Detection",
                    use_container_width=True
                )

                # Classify detected faces
                if len(face_crops) > 0:

                    for face_index, face in enumerate(face_crops):

                        with st.spinner(
                            f"Analyzing Frame {i + 1}, Face {face_index + 1}..."
                        ):
                            results = classify_face(face)

                        prediction = max(
                            results,
                            key=lambda result: result["score"]
                        )

                        st.write(
                            f"Face {face_index + 1}: "
                            f"{prediction['label']} "
                            f"({prediction['score'] * 100:.2f}%)"
                        )

                else:
                    st.write("No faces detected in this frame.")

        else:
            st.warning(
                "No frames could be extracted from the video."
            )

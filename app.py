
import streamlit as st
import cv2
import numpy as np

from utils.face_detection import detect_faces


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

            # Display number of detected faces
            st.write(
                "Number of faces detected:",
                len(face_crops)
            )

            # Display extracted face crops
            if len(face_crops) > 0:

                st.subheader("Extracted Faces")

                for i, face in enumerate(face_crops):

                    st.image(
                        cv2.cvtColor(face, cv2.COLOR_BGR2RGB),
                        caption=f"Face {i + 1}",
                        use_container_width=True
                    )

            else:
                st.warning("No faces detected in this image.")

    # VIDEO PROCESSING
    elif uploaded_file.type.startswith("video"):

        st.subheader("Uploaded Video")

        st.video(uploaded_file)

        st.info(
            "Video face detection will be implemented next."
        )

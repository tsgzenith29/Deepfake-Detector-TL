
import streamlit as st
import cv2
import numpy as np
import tempfile
import os

from utils.face_detection import detect_faces
from utils.video_processing import extract_frames
from utils.deepfake_classifier import classify_face, get_prediction_breakdown


def display_prediction_result(heading, breakdown):
    """
    Display a face's predicted label, Real/Fake percentages, and progress bars.

    Shared by both image and video analysis so every detected face uses
    the same organized result layout.
    """
    label = breakdown["label"]
    real_score = breakdown["real_score"]
    fake_score = breakdown["fake_score"]
    top_score_percent = breakdown["score"] * 100

    real_display = (
        f"{real_score * 100:.2f}%" if real_score is not None else "N/A"
    )
    fake_display = (
        f"{fake_score * 100:.2f}%" if fake_score is not None else "N/A"
    )

    with st.container(border=True):
        st.markdown(f"#### {heading}")

        # Summary metrics for the final label and both class scores
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Predicted label", label)
        with col2:
            st.metric("Real score", real_display)
        with col3:
            st.metric("Fake score", fake_display)

        # Text + icon status banner (does not rely on color alone)
        if label == "Real":
            st.success(
                f"Highest-scoring label: Real ({top_score_percent:.2f}%)",
                icon=":material/verified:"
            )
        else:
            st.warning(
                f"Highest-scoring label: Fake ({top_score_percent:.2f}%)",
                icon=":material/warning:"
            )

        # Visual progress bars for Real and Fake scores
        if real_score is not None:
            st.progress(real_score, text=f"Real score: {real_display}")
        else:
            st.caption("Real score: Not returned by the model.")

        if fake_score is not None:
            st.progress(fake_score, text=f"Fake score: {fake_display}")
        else:
            st.caption("Fake score: Not returned by the model.")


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

# Disclaimer about score interpretation
st.info(
    "Model scores are relative classifier outputs for each label. "
    "They are not guaranteed calibrated probabilities and do not prove "
    "whether an image or video is authentic or AI-manipulated.",
    title="Disclaimer",
    icon=":material/info:"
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
                width="stretch",
                alt="Original uploaded image"
            )

            # Display face detection result
            st.subheader("Face Detection Result")

            st.image(
                cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB),
                caption="Detected Faces",
                width="stretch",
                alt="Uploaded image showing detected faces"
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
                        width="stretch",
                        alt=f"Extracted face {i + 1} from uploaded image"
                    )

                    # Classify each detected face separately
                    try:
                        with st.spinner(
                            f"Analyzing Face {i + 1}..."
                        ):
                            results = classify_face(face)

                        # Extract winning label and Real/Fake scores
                        breakdown = get_prediction_breakdown(results)

                        display_prediction_result(
                            f"Face {i + 1} Result",
                            breakdown
                        )

                    except ValueError as error:
                        st.error(
                            f"Could not determine a valid prediction for "
                            f"Face {i + 1}: {error}"
                        )

                    except Exception as error:
                        st.error(
                            f"An error occurred while analyzing "
                            f"Face {i + 1}: {error}"
                        )

            else:
                st.warning("No faces detected in this image.")

    # VIDEO PROCESSING
    elif uploaded_file.type.startswith("video"):

        st.subheader("Uploaded Video")

        st.video(
            uploaded_file,
            alt="Uploaded video for deepfake analysis"
        )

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
                    width="stretch",
                    alt=f"Video frame {i + 1} showing detected faces"
                )

                # Classify each detected face separately
                if len(face_crops) > 0:

                    for face_index, face in enumerate(face_crops):

                        try:
                            with st.spinner(
                                f"Analyzing Frame {i + 1}, Face {face_index + 1}..."
                            ):
                                results = classify_face(face)

                            # Extract winning label and Real/Fake scores
                            breakdown = get_prediction_breakdown(results)

                            display_prediction_result(
                                f"Frame {i + 1} - Face {face_index + 1} Result",
                                breakdown
                            )

                        except ValueError as error:
                            st.error(
                                f"Frame {i + 1}, Face {face_index + 1}: "
                                f"Could not determine a valid prediction ({error})"
                            )

                        except Exception as error:
                            st.error(
                                f"Frame {i + 1}, Face {face_index + 1}: "
                                f"Error during analysis ({error})"
                            )

                else:
                    st.write("No faces detected in this frame.")

        else:
            st.warning(
                "No frames could be extracted from the video."
            )

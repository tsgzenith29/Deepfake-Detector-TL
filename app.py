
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


def analyze_detected_faces(face_crops, context_label="", show_face_crops=False):
    """
    Classify each detected face independently and render its result card.

    Shared by both image and video pipelines so prediction validation,
    error handling, and result display stay identical everywhere.
    """
    for face_index, face in enumerate(face_crops):
        face_number = face_index + 1

        # Build clear labels for image vs video frame context
        if context_label:
            face_label = f"{context_label}, Face {face_number}"
            card_heading = f"{context_label} - Face {face_number} Result"
        else:
            face_label = f"Face {face_number}"
            card_heading = f"Face {face_number} Result"

        # Show each cropped face separately when analyzing a still image
        if show_face_crops:
            st.write(f"### Face {face_number}")
            st.image(
                cv2.cvtColor(face, cv2.COLOR_BGR2RGB),
                caption=f"Extracted Face {face_number}",
                width="stretch",
                alt=f"Extracted face {face_number} from uploaded image"
            )

        # Isolate errors per face so one failure does not stop other faces
        try:
            with st.spinner(f"Analyzing {face_label}..."):
                results = classify_face(face)

            # Reuse shared validation and score-breakdown logic
            breakdown = get_prediction_breakdown(results)

            display_prediction_result(card_heading, breakdown)

        except ValueError as error:
            st.error(
                f"{face_label}: Could not determine a valid prediction ({error})"
            )

        except Exception as error:
            st.error(
                f"{face_label}: Error during analysis ({error})"
            )


def process_image_upload(uploaded_file):
    """Run the complete image detection and classification pipeline."""
    # Read uploaded bytes safely (works reliably across Streamlit reruns)
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes:
        st.error("The uploaded image file is empty.")
        return

    try:
        file_bytes = np.frombuffer(raw_bytes, dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except Exception as error:
        st.error(f"Could not decode the uploaded image: {error}")
        return

    if image is None:
        st.error("Could not read the uploaded image.")
        return

    # Detect faces with MediaPipe
    try:
        annotated_image, face_crops = detect_faces(image)
    except Exception as error:
        st.error(f"Face detection failed for this image: {error}")
        return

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

    st.write("Number of faces detected:", len(face_crops))

    # Classify each detected face using the shared analysis helper
    if len(face_crops) > 0:
        st.subheader("Deepfake Classification Results")
        analyze_detected_faces(face_crops, show_face_crops=True)
    else:
        st.warning("No faces detected in this image.")


def process_video_upload(uploaded_file):
    """Run the complete video frame-extraction and classification pipeline."""
    st.subheader("Uploaded Video")
    st.video(
        uploaded_file,
        alt="Uploaded video for deepfake analysis"
    )

    video_bytes = uploaded_file.getvalue()
    if not video_bytes:
        st.error("The uploaded video file is empty.")
        return

    video_extension = os.path.splitext(uploaded_file.name)[1]
    temp_video_path = None

    # Save the video temporarily and always clean it up afterward
    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=video_extension
        ) as temp_video:
            temp_video_path = temp_video.name
            temp_video.write(video_bytes)

        frames = extract_frames(temp_video_path)

    except Exception as error:
        st.error(f"Could not process the uploaded video: {error}")
        return

    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.remove(temp_video_path)
            except OSError:
                pass

    st.write("Total frames extracted:", len(frames))

    if len(frames) == 0:
        st.warning("No frames could be extracted from the video.")
        return

    st.subheader("Video Frame Analysis")

    # Detect and classify faces in each extracted frame
    for frame_index, frame in enumerate(frames):
        frame_label = f"Frame {frame_index + 1}"
        st.write(f"### {frame_label}")

        try:
            annotated_frame, face_crops = detect_faces(frame)
        except Exception as error:
            st.error(f"{frame_label}: Face detection failed ({error})")
            continue

        st.write("Faces detected:", len(face_crops))

        st.image(
            cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
            caption=f"{frame_label} - Face Detection",
            width="stretch",
            alt=f"Video frame {frame_index + 1} showing detected faces"
        )

        # Classify each detected face using the shared analysis helper
        if len(face_crops) > 0:
            analyze_detected_faces(
                face_crops,
                context_label=frame_label,
                show_face_crops=False
            )
        else:
            st.write("No faces detected in this frame.")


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


# Process uploaded file using the matching integrated pipeline
if uploaded_file is not None:
    file_type = uploaded_file.type or ""

    if file_type.startswith("image"):
        st.success("File uploaded successfully!")
        process_image_upload(uploaded_file)

    elif file_type.startswith("video"):
        st.success("File uploaded successfully!")
        process_video_upload(uploaded_file)

    else:
        st.error(
            "Unsupported file type. Please upload a JPG, PNG, MP4, or MOV file."
        )

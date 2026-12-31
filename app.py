import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from utils.deepfake_classifier import classify_face, get_prediction_breakdown
from utils.face_detection import detect_faces
from utils.video_processing import extract_frames


# ---------------------------------------------------------------------
# Page setup and visual system
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="Deepfake Detector | Media Lab",
    page_icon="microscope",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --lab-bg: #0b1016;
        --lab-panel: #111a23;
        --lab-panel-2: #16222d;
        --lab-line: rgba(151, 178, 197, .16);
        --lab-muted: #91a2b1;
        --lab-text: #e8f0f5;
        --lab-cyan: #62d8d0;
        --lab-blue: #78a9ff;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(46, 116, 135, .17), transparent 34rem),
            radial-gradient(ellipse at 92% 12%, rgba(66, 91, 145, .13), transparent 32rem),
            var(--lab-bg);
        color: var(--lab-text);
        font-family: 'Manrope', sans-serif;
    }
    [data-testid="stHeader"] { background: rgba(11,16,22,.82); }
    [data-testid="stSidebar"] { background: #101923; }
    .block-container { padding-top: 2.1rem; padding-bottom: 3rem; max-width: 1320px; }
    h1, h2, h3, h4, p, label { font-family: 'Manrope', sans-serif; }
    h1 { letter-spacing: -1.8px; font-weight: 800 !important; }
    h2, h3 { letter-spacing: -.5px; }
    .lab-kicker {
        color: var(--lab-cyan); font-family: 'DM Mono', monospace;
        font-size: .72rem; letter-spacing: .16em; text-transform: uppercase;
        margin-bottom: .55rem;
    }
    .lab-subtitle { color: var(--lab-muted); max-width: 760px; line-height: 1.7; }
    .lab-panel {
        background: linear-gradient(145deg, rgba(22,34,45,.94), rgba(15,24,33,.96));
        border: 1px solid var(--lab-line); border-radius: 16px;
        padding: 1.15rem 1.25rem; margin: .5rem 0 1rem 0;
    }
    .lab-stat-label {
        color: var(--lab-muted); font:  .68rem 'DM Mono', monospace;
        letter-spacing: .11em; text-transform: uppercase;
    }
    .lab-stat-value { color: var(--lab-text); font-size: 1.35rem; font-weight: 800; margin-top: .2rem; }
    .lab-note { color: var(--lab-muted); font-size: .82rem; line-height: 1.55; }
    .lab-frame-tag {
        display: inline-block; border: 1px solid rgba(98,216,208,.35);
        color: var(--lab-cyan); border-radius: 6px; padding: .28rem .55rem;
        font: .72rem 'DM Mono', monospace; letter-spacing: .06em;
    }
    .lab-divider { height: 1px; background: var(--lab-line); margin: 1.2rem 0; }
    div[data-testid="stMetric"] {
        background: rgba(17,26,35,.8); border: 1px solid var(--lab-line);
        border-radius: 12px; padding: .7rem .85rem;
    }
    div.stButton > button {
        border-radius: 9px; border: 1px solid rgba(120,169,255,.32);
        min-height: 2.7rem; font-weight: 700;
        transition: border-color .15s ease, transform .15s ease, background .15s ease;
    }
    div.stButton > button:hover { border-color: var(--lab-cyan); transform: translateY(-1px); }
    div[data-testid="stFileUploader"] {
        background: rgba(17,26,35,.72); border: 1px dashed rgba(98,216,208,.32);
        border-radius: 14px; padding: .5rem;
    }
    div[data-testid="stProgress"] > div > div { background-color: var(--lab-cyan); }
    [data-testid="stCaptionContainer"] { color: var(--lab-muted); }
    </style>
    """,
    unsafe_allow_html=True,
)


DISCLAIMER = (
    "Model scores are relative classifier outputs for each label. They are not "
    "guaranteed calibrated probabilities and do not prove whether media is "
    "authentic or AI-manipulated."
)


# ---------------------------------------------------------------------
# Analysis functions: compute once, then navigate cached results
# ---------------------------------------------------------------------
def _analyze_one_face(face, label):
    """Return a prediction breakdown or a readable per-face error."""
    try:
        raw_predictions = classify_face(face)
        return {"breakdown": get_prediction_breakdown(raw_predictions), "error": None}
    except ValueError as error:
        return {"breakdown": None, "error": f"{label}: Could not determine a valid prediction ({error})"}
    except Exception as error:
        return {"breakdown": None, "error": f"{label}: Error during analysis ({error})"}


def _analyze_image_bytes(raw_bytes):
    if not raw_bytes:
        raise ValueError("The uploaded image file is empty.")

    try:
        image = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as error:
        raise RuntimeError(f"Could not decode the uploaded image: {error}") from error

    if image is None:
        raise ValueError("Could not read the uploaded image.")

    try:
        annotated, face_crops = detect_faces(image)
    except Exception as error:
        raise RuntimeError(f"Face detection failed for this image: {error}") from error

    faces = []
    for index, face in enumerate(face_crops, start=1):
        faces.append({
            "crop": face,
            **_analyze_one_face(face, f"Face {index}"),
        })

    return {
        "kind": "image",
        "image": image,
        "annotated": annotated,
        "faces": faces,
        "name": st.session_state.get("source_name", "Uploaded image"),
    }


def _analyze_video_bytes(raw_bytes, filename):
    if not raw_bytes:
        raise ValueError("The uploaded video file is empty.")

    suffix = os.path.splitext(filename)[1].lower() or ".mp4"
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_path = temp_file.name
            temp_file.write(raw_bytes)
        frames = extract_frames(temp_path)
    except Exception as error:
        raise RuntimeError(f"Could not process the uploaded video: {error}") from error
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass

    if not frames:
        raise ValueError("No frames could be extracted from the video.")

    analyzed_frames = []
    progress = st.progress(0, text="Preparing frame analysis...")
    total = len(frames)

    for frame_index, frame in enumerate(frames):
        frame_record = {
            "frame": frame,
            "annotated": None,
            "faces": [],
            "detection_error": None,
        }
        try:
            annotated, face_crops = detect_faces(frame)
            frame_record["annotated"] = annotated
            for face_index, face in enumerate(face_crops, start=1):
                frame_record["faces"].append({
                    "crop": face,
                    **_analyze_one_face(face, f"Frame {frame_index + 1}, Face {face_index}"),
                })
        except Exception as error:
            frame_record["detection_error"] = (
                f"Frame {frame_index + 1}: Face detection failed ({error})"
            )
        analyzed_frames.append(frame_record)
        progress.progress(
            (frame_index + 1) / total,
            text=f"Analyzing sampled frame {frame_index + 1} of {total}",
        )

    progress.empty()
    return {
        "kind": "video",
        "frames": analyzed_frames,
        "name": filename,
    }


# ---------------------------------------------------------------------
# Shared result components
# ---------------------------------------------------------------------
def display_prediction_result(heading, breakdown):
    label = breakdown["label"]
    real_score = breakdown["real_score"]
    fake_score = breakdown["fake_score"]
    top_score = breakdown["score"] * 100
    real_text = f"{real_score * 100:.2f}%" if real_score is not None else "N/A"
    fake_text = f"{fake_score * 100:.2f}%" if fake_score is not None else "N/A"

    with st.container(border=True):
        st.markdown(f"#### {heading}")
        col1, col2, col3 = st.columns(3)
        col1.metric("Predicted label", label)
        col2.metric("Real score", real_text)
        col3.metric("Fake score", fake_text)

        if label == "Real":
            st.success(f"Highest-scoring label: Real ({top_score:.2f}%)", icon=":material/verified:")
        else:
            st.warning(f"Highest-scoring label: Fake ({top_score:.2f}%)", icon=":material/warning:")

        if real_score is not None:
            st.progress(real_score, text=f"Real score: {real_text}")
        else:
            st.caption("Real score: Not returned by the model.")
        if fake_score is not None:
            st.progress(fake_score, text=f"Fake score: {fake_text}")
        else:
            st.caption("Fake score: Not returned by the model.")


def render_face_results(faces, context=""):
    if not faces:
        st.info("No faces detected in this frame.")
        return

    for index, face_record in enumerate(faces, start=1):
        heading = f"{context}  |  Face {index}" if context else f"Face {index}"
        if face_record["error"]:
            st.error(face_record["error"])
            continue
        with st.expander(f"Face {index}  |  inspect crop", expanded=(len(faces) == 1)):
            st.image(
                cv2.cvtColor(face_record["crop"], cv2.COLOR_BGR2RGB),
                caption=f"Detected face {index}",
                width="stretch",
            )
        display_prediction_result(heading, face_record["breakdown"])


def _render_header(section, title, subtitle):
    st.markdown(f'<div class="lab-kicker">{section}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="lab-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def _go_to_upload():
    st.session_state.screen = "upload"
    st.session_state.analysis = None


# ---------------------------------------------------------------------
# Upload studio
# ---------------------------------------------------------------------
def render_upload_page():
    _render_header(
        "CV LAB / 01  -  INGEST",
        "Deepfake Detector",
        "A practical inspection bench for image and video media. Upload a file, "
        "run face-level analysis, then inspect each sampled frame and its model output.",
    )

    st.markdown(
        f'<div class="lab-panel"><div class="lab-stat-label">MODEL INTERPRETATION</div>'
        f'<div class="lab-note" style="margin-top:.45rem">{DISCLAIMER}</div></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.65, 1], gap="large")
    with left:
        st.markdown("### 01 / Select source media")
        uploaded = st.file_uploader(
            "Drop an image or video into the lab",
            type=["jpg", "jpeg", "png", "mp4", "mov"],
            key="media_uploader",
            help="Supported formats: JPG, JPEG, PNG, MP4 and MOV.",
        )
        if uploaded is not None:
            st.session_state.source_name = uploaded.name
            st.session_state.source_type = uploaded.type or ""
            st.session_state.source_bytes = uploaded.getvalue()
            ext = os.path.splitext(uploaded.name)[1].lower()
            kind = "Image" if ext in {".jpg", ".jpeg", ".png"} else "Video"
            st.markdown(
                f'<div class="lab-panel"><div class="lab-stat-label">FILE QUEUED</div>'
                f'<div class="lab-stat-value">{uploaded.name}</div>'
                f'<div class="lab-note">{kind} source  |  {len(uploaded.getvalue()):,} bytes  |  ready for inspection</div></div>',
                unsafe_allow_html=True,
            )
            if kind == "Image":
                try:
                    image_bytes = uploaded.getvalue()
                    preview = None
                    if image_bytes:
                        preview = cv2.imdecode(
                            np.frombuffer(image_bytes, dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )

                    if preview is not None:
                        st.image(
                            cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                            caption="Source preview",
                            width="stretch",
                        )
                    else:
                        st.caption(
                            "Image preview unavailable. Click Analyze media to see the file validation result."
                        )
                except Exception:
                    st.caption(
                        "Image preview unavailable. Click Analyze media to validate the uploaded file."
                    )
            else:
                st.video(uploaded)

        analyze_clicked = st.button(
            "Analyze media",
            type="primary",
            use_container_width=True,
            disabled=uploaded is None,
        )

    with right:
        st.markdown("### 02 / Analysis protocol")
        st.markdown(
            """
            <div class="lab-panel">
              <div class="lab-stat-label">PIPELINE</div>
              <p><b>01</b> &nbsp; Decode source media</p>
              <p><b>02</b> &nbsp; Detect faces with MediaPipe</p>
              <p><b>03</b> &nbsp; Classify each face</p>
              <p><b>04</b> &nbsp; Inspect frame-level outputs</p>
              <div class="lab-divider"></div>
              <div class="lab-stat-label">VIDEO SAMPLING</div>
              <p class="lab-note">The current extractor samples at a fixed interval of 30 frames, with a maximum of 30 sampled frames. Results are per face and per sampled frame; no single video-wide verdict is calculated.</p>
            </div>
            <div class="lab-panel">
              <div class="lab-stat-label">ENGINE</div>
              <p><b>MediaPipe</b>  |  BlazeFace Full-Range</p>
              <p><b>Vision Transformer</b>  |  Hugging Face</p>
              <p><b>Inference</b>  |  CPU</p>
              <div class="lab-note">This tool is an experimental aid, not forensic proof.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if analyze_clicked and uploaded is not None:
        name = uploaded.name
        ext = os.path.splitext(name)[1].lower()
        try:
            with st.spinner("Running the detection and classification pipeline..."):
                if ext in {".jpg", ".jpeg", ".png"}:
                    result = _analyze_image_bytes(uploaded.getvalue())
                elif ext in {".mp4", ".mov"}:
                    result = _analyze_video_bytes(uploaded.getvalue(), name)
                else:
                    raise ValueError("Unsupported file type. Please upload a JPG, PNG, MP4, or MOV file.")
            st.session_state.analysis = result
            st.session_state.screen = "results"
            st.session_state.frame_index = 0
            st.rerun()
        except Exception as error:
            st.error(str(error))


# ---------------------------------------------------------------------
# Frame inspector and slideshow
# ---------------------------------------------------------------------
def _sync_frame_slider():
    st.session_state.frame_index = int(st.session_state.frame_slider) - 1


def render_video_inspector():
    result = st.session_state.analysis
    frames = result["frames"]
    count = len(frames)

    if count == 0:
        st.warning("No frames are available to inspect.")
        return

    index = min(max(int(st.session_state.get("frame_index", 0)), 0), count - 1)
    record = frames[index]

    st.markdown("### Frame-by-frame review")
    st.markdown(
        f'<span class="lab-frame-tag">FRAME {index + 1:02d} / {count:02d}</span>',
        unsafe_allow_html=True,
    )
    st.progress((index + 1) / count, text=f"Inspection position  |  {index + 1} of {count}")

    if record["detection_error"]:
        st.error(record["detection_error"])
    else:
        display_frame = record["annotated"] if record["annotated"] is not None else record["frame"]
        st.image(
            cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB),
            caption=f"Sampled frame {index + 1}  |  detected-face overlay",
            width="stretch",
        )
        st.markdown("### Face-level findings")
        render_face_results(record["faces"], context=f"Frame {index + 1}")

    st.markdown('<div class="lab-divider"></div>', unsafe_allow_html=True)
    previous_col, position_col, next_col = st.columns([1, 1.4, 1])
    with previous_col:
        if st.button(
            "Previous",
            use_container_width=True,
            disabled=(index == 0),
            key="previous_frame",
        ):
            st.session_state.frame_index = index - 1
            st.rerun()
    with position_col:
        st.markdown(
            f'<div style="text-align:center;padding:.65rem 0;color:#91a2b1;'
            f'font-family:DM Mono,monospace">FRAME {index + 1:02d} / {count:02d}</div>',
            unsafe_allow_html=True,
        )
    with next_col:
        if st.button(
            "Next",
            use_container_width=True,
            disabled=(index >= count - 1),
            key="next_frame",
        ):
            st.session_state.frame_index = index + 1
            st.rerun()

    # Keep the slider synchronized with button navigation.
    if count > 1:
        st.session_state.frame_slider = index + 1
        st.slider(
            "Jump to sampled frame",
            min_value=1,
            max_value=count,
            key="frame_slider",
            on_change=_sync_frame_slider,
        )
    else:
        st.caption("Only one sampled frame is available.")


# ---------------------------------------------------------------------
# Results screen
# ---------------------------------------------------------------------
def render_results_page():
    result = st.session_state.analysis
    _render_header(
        "CV LAB / 02  -  INSPECT",
        "Analysis workspace",
        f"Source: {result['name']}  |  Review the detected faces and the classifier's output.",
    )

    top_left, top_right = st.columns([1, 1])
    with top_left:
        if st.button("Back to upload", key="back_upload"):
            _go_to_upload()
            st.rerun()
    with top_right:
        if st.button("+ New analysis", key="new_analysis"):
            _go_to_upload()
            st.rerun()

    if result["kind"] == "image":
        st.markdown("### Image inspection")
        image_col, details_col = st.columns([1.35, 1], gap="large")
        with image_col:
            st.image(
                cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB),
                caption="Source image with detected-face overlay",
                width="stretch",
            )
        with details_col:
            st.markdown("### Detection summary")
            st.metric("Faces detected", len(result["faces"]))
            render_face_results(result["faces"])
    else:
        st.metric("Sampled frames", len(result["frames"]))
        render_video_inspector()

    st.caption(DISCLAIMER)


# ---------------------------------------------------------------------
# Application router
# ---------------------------------------------------------------------
if "screen" not in st.session_state:
    st.session_state.screen = "upload"
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "frame_index" not in st.session_state:
    st.session_state.frame_index = 0
    st.session_state.playing = False

if st.session_state.screen == "results" and st.session_state.analysis is not None:
    render_results_page()
else:
    render_upload_page()

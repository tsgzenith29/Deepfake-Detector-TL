import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🕵️",
    layout="centered"
)

# Application title
st.title("🕵️ Deepfake Detector")

# Description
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

# Display uploaded media
if uploaded_file is not None:

    st.success("File uploaded successfully!")

    if uploaded_file.type.startswith("image"):
        st.image(uploaded_file, caption="Uploaded Image")

    elif uploaded_file.type.startswith("video"):
        st.video(uploaded_file)

    st.info("Deepfake detection functionality will be added soon.")
# Deepfake Detector

A Streamlit-based computer vision application that analyzes uploaded images and short videos by detecting faces and classifying the detected face crops as **Real** or **Fake** using a pretrained deepfake-detection model.

> **Important:** This project is an educational demonstration, not a forensic verification tool. The model's scores are raw classifier outputs, not calibrated probabilities. A prediction does not prove that an image or video is authentic or manipulated. False positives and false negatives are possible.

## Features

- Upload an image (`.jpg`, `.jpeg`, or `.png`) for face detection and classification.
- Upload a short video (`.mp4` or `.mov`) for sampled-frame analysis.
- Detect faces with MediaPipe Face Detector using the BlazeFace Full-Range model.
- Classify detected face crops with a pretrained Vision Transformer (ViT) model from Hugging Face.
- Display the model's Real/Fake scores for analyzed faces.
- Handle individual face and frame processing errors without necessarily stopping the entire upload pipeline.
- Run automated unit and Streamlit application-pipeline tests.

## How it works

### Image workflow

1. The user uploads an image through the Streamlit interface.
2. OpenCV decodes the image.
3. MediaPipe Face Detector detects faces using the BlazeFace Full-Range model.
4. Detected face regions are cropped from the image.
5. Each face crop is passed to the pretrained classifier.
6. The application validates the prediction output and displays the top prediction and Real/Fake score breakdown for each successfully analyzed face.

### Video workflow

1. The user uploads a video.
2. The application writes the uploaded video to a temporary file so OpenCV can read it.
3. OpenCV samples frames at a fixed interval: by default, every 30th frame, with a maximum of 30 extracted frames.
4. MediaPipe detects faces in the sampled frames.
5. Each detected face crop is classified independently by the pretrained model.
6. The application displays the results for the analyzed faces and frames.
7. The temporary video file is removed in a cleanup step.

**Video-analysis scope:** The current implementation reports predictions for individual detected faces in sampled frames. It does not calculate a single overall video verdict or aggregate frame-level scores into one video-level score. Because frames are sampled at a fixed frame interval, the number of frames analyzed depends on the video's length and frame rate.

## Technology stack

| Component | Technology |
|---|---|
| Web interface | Streamlit |
| Image and video processing | OpenCV |
| Face detection | MediaPipe Tasks API |
| Face-detection model | BlazeFace Full-Range (`.tflite`) |
| Deepfake classification | Hugging Face Transformers |
| Classifier architecture | Vision Transformer (ViT) |
| Inference framework | PyTorch |
| Automated testing | Python `unittest`, `unittest.mock`, Streamlit `AppTest` |

### Pretrained classifier

The application uses [`Hemg/Deepfake-Detection`](https://huggingface.co/Hemg/Deepfake-Detection), a pretrained image-classification model based on a Vision Transformer (ViT).

- The model's two class labels are **Fake** and **Real**.
- Face crops are processed by the model's image processor (224 × 224 input size).
- Inference is configured to run on the CPU.
- Model weights may be downloaded from Hugging Face the first time the classifier is initialized, if they are not already cached locally.

The model's published performance claims should not be treated as independently verified results for this project. This repository does not currently include a benchmark evaluation establishing real-world accuracy.

## Project structure

```text
Deepfake-Detector-TL/
├── app.py
├── requirements.txt
├── README.md
├── models/
│   ├── blaze_face_full_range.tflite
│   └── blaze_face_short_range.tflite
├── utils/
│   ├── face_detection.py
│   ├── video_processing.py
│   └── deepfake_classifier.py
└── tests/
    ├── test_deepfake_classifier.py
    ├── test_video_processing.py
    └── test_app_pipelines.py
```

The Full-Range BlazeFace model is used by the current face-detection pipeline. The Short-Range model is present in the repository but is not the active model in that pipeline.

## Installation

### 1. Clone the repository

This project is maintained in a fork of the original project:

```powershell
git clone https://github.com/tsgzenith29/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

### 2. Create a virtual environment

Python 3.13.3 was used during development. Package compatibility can vary by platform and Python version.

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

If PowerShell blocks script execution in the current session, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The direct dependencies are pinned in `requirements.txt`. Installing PyTorch and the other packages may take some time.

## Run the application

From the repository root, with the virtual environment activated:

```powershell
python -m streamlit run app.py
```

Alternatively, without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in a browser, then upload an image or video for analysis.

## Run automated tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The current test suite contains **52 automated tests**:

| Test module | Coverage | Tests |
|---|---|---:|
| `tests/test_deepfake_classifier.py` | Classifier input validation, prediction validation, top prediction and score breakdown | 24 |
| `tests/test_video_processing.py` | Video input validation, frame extraction/sampling and resource cleanup | 11 |
| `tests/test_app_pipelines.py` | Streamlit application pipelines, upload/error handling and face-result processing | 17 |
| **Total** | | **52** |

These tests check application logic and expected handling of test cases. They do not measure the classifier's real-world accuracy or establish that its predictions are correct for arbitrary media.

## Limitations

- The classifier can produce false positives and false negatives.
- Prediction scores are not calibrated probabilities and should not be interpreted as certainty.
- Video analysis samples frames at a fixed interval rather than analyzing every frame.
- The current video pipeline does not aggregate predictions into one overall video score or verdict.
- Inference is configured for CPU execution and may be slow for uploads containing many detected faces.
- Results depend on face-detection quality, face-crop size and image/video quality.
- The project has not been validated through a comprehensive benchmark evaluation in this repository.
- Deployment to a public hosting platform is not currently documented as completed.

## Possible future improvements

The following are potential extensions, not features currently claimed as implemented:

- Evaluate the classifier on a suitable, clearly documented benchmark dataset.
- Report precision, recall, F1-score and a confusion matrix using a reproducible evaluation procedure.
- Investigate false positives and false negatives and compare alternative pretrained models.
- Explore more adaptive video-frame sampling.
- Design and validate a transparent method for summarizing frame-level predictions at video level.
- Improve handling of image orientation, transparent images and video rotation metadata.
- Add upload-size limits and clearer processing-progress feedback.
- Prepare a demonstration video and consider deployment after testing the hosting environment.

## Learning resources

- [Streamlit documentation](https://docs.streamlit.io/)
- [OpenCV documentation](https://docs.opencv.org/)
- [MediaPipe documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/)
- [PyTorch documentation](https://pytorch.org/docs/stable/)
- [Pretrained classifier: Hemg/Deepfake-Detection](https://huggingface.co/Hemg/Deepfake-Detection)

## Acknowledgement

This work was developed as part of the Tinkering Labs winter project. The original project repository is maintained by [Priyanshi Patel](https://github.com/priyanshi-717) at [priyanshi-717/Deepfake-Detector-TL](https://github.com/priyanshi-717/Deepfake-Detector-TL). This repository is the contributor's fork.

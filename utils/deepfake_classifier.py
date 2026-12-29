
import math
from numbers import Real

import cv2
from PIL import Image
from transformers import pipeline

MODEL_NAME = "Hemg/Deepfake-Detection"

# Cache the loaded pipeline so the model is only initialized once
_classifier = None


def load_classifier():
    """
    Load and cache the pretrained HuggingFace deepfake classifier on CPU.
    """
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
    """
    Run the deepfake classifier on a single cropped BGR face image.

    Returns the raw list of prediction dictionaries from the model,
    where each item contains "label" and "score".
    """
    if face_bgr is None or not hasattr(face_bgr, "size") or face_bgr.size == 0:
        raise ValueError("Invalid face image provided.")

    if not hasattr(face_bgr, "ndim") or face_bgr.ndim != 3 or face_bgr.shape[2] != 3:
        raise ValueError("Expected a 3-channel BGR face image.")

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


def _validate_predictions(results):
    """
    Validate raw model predictions and return clean {"label", "score"} dicts.

    Raises:
        ValueError: If results are empty, not a list/tuple, or contain
            no valid predictions.
    """
    if not isinstance(results, (list, tuple)) or len(results) == 0:
        raise ValueError(
            "No predictions were returned by the model."
        )

    valid_predictions = []

    for result in results:
        if not isinstance(result, dict):
            continue

        label = result.get("label")
        score = result.get("score")

        # Label must be a non-empty string
        if not isinstance(label, str) or not label.strip():
            continue

        # Score must be a finite real number in [0.0, 1.0] (exclude booleans)
        if isinstance(score, bool) or not isinstance(score, Real):
            continue

        score_value = float(score)
        if not math.isfinite(score_value) or not (0.0 <= score_value <= 1.0):
            continue

        valid_predictions.append({
            "label": label.strip(),
            "score": score_value
        })

    if not valid_predictions:
        raise ValueError(
            "No valid predictions found in the model output."
        )

    return valid_predictions


def get_top_prediction(results):
    """
    Select the highest-scoring valid prediction from model output.

    Args:
        results: Sequence of prediction dicts, each with "label" (str)
            and "score" (finite number between 0.0 and 1.0).

    Returns:
        dict: {"label": <predicted label>, "score": <model score float>}

    Raises:
        ValueError: If results are empty, not a list/tuple, or contain
            no valid predictions.
    """
    valid_predictions = _validate_predictions(results)

    # Choose the valid prediction with the highest model score
    top_prediction = max(
        valid_predictions,
        key=lambda prediction: prediction["score"]
    )

    return {
        "label": top_prediction["label"],
        "score": top_prediction["score"]
    }


def get_prediction_breakdown(results):
    """
    Extract the winning Real/Fake label along with both Real and Fake scores.

    Args:
        results: Sequence of prediction dicts returned by `classify_face`.

    Returns:
        dict: {
            "label": "Real" or "Fake",
            "score": winning label score in [0.0, 1.0],
            "real_score": Real score in [0.0, 1.0] or None if not returned,
            "fake_score": Fake score in [0.0, 1.0] or None if not returned
        }

    Raises:
        ValueError: If predictions are empty, invalid, or contain neither
            a valid "Real" nor "Fake" label.
    """
    valid_predictions = _validate_predictions(results)

    real_fake_predictions = []
    label_scores = {"real": None, "fake": None}

    for prediction in valid_predictions:
        normalized_label = prediction["label"].lower()
        if normalized_label not in label_scores:
            continue

        score_value = prediction["score"]
        real_fake_predictions.append({
            "label": normalized_label.capitalize(),
            "score": score_value
        })

        # Keep the highest valid score if a label appears more than once
        current_score = label_scores[normalized_label]
        if current_score is None or score_value > current_score:
            label_scores[normalized_label] = score_value

    if not real_fake_predictions:
        raise ValueError(
            "Expected Real and/or Fake prediction labels in the model output."
        )

    # Reuse Day 5 helper to pick the highest-scoring Real/Fake label
    top_prediction = get_top_prediction(real_fake_predictions)

    return {
        "label": top_prediction["label"],
        "score": top_prediction["score"],
        "real_score": label_scores["real"],
        "fake_score": label_scores["fake"]
    }

"""Automated regression tests for the integrated pipelines in app.py.

Uses Streamlit's in-process AppTest runner because app.py executes top-level
Streamlit UI commands on import. External face detection, frame extraction,
and model inference are mocked so no real model weights or personal media are
ever loaded.
"""

import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_PATH = os.path.join(PROJECT_DIR, "app.py")


def _make_png_bytes(color=(128, 128, 128), size=64):
    """Encode a small solid-color BGR image into PNG bytes."""
    image = np.full((size, size, 3), color, dtype=np.uint8)
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Failed to encode synthetic PNG bytes.")
    return buffer.tobytes()


def _click_analyze(at):
    """Submit the uploaded file through the redesigned upload workflow."""
    analyze_buttons = [
        button for button in at.button
        if button.label == "Analyze media"
    ]
    if not analyze_buttons:
        raise AssertionError("Analyze media button was not rendered.")
    analyze_buttons[0].click().run()


def _make_face(value):
    """Create a small synthetic 3-channel BGR face crop with distinct mean value."""
    return np.full((32, 32, 3), value, dtype=np.uint8)


class TestAppInitialAndRouting(unittest.TestCase):
    """Tests for initial page load and upload MIME-type routing."""

    def test_initial_load_renders_disclaimer_without_exceptions(self):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        self.assertFalse(at.exception)
        disclaimer_blocks = [
            item.value.lower() for item in at.markdown
        ]
        disclaimer = " ".join(disclaimer_blocks)
        self.assertIn("calibrated", disclaimer)
        self.assertIn("prove", disclaimer)

    def test_invalid_image_upload_shows_validation_error(self):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.file_uploader[0].upload("file.jpg", b"arbitrary", "image/jpeg").run()
        _click_analyze(at)
        _click_analyze(at)
        self.assertFalse(at.exception)
        self.assertTrue(
            any("Could not read the uploaded image" in err.value for err in at.error)
        )


class TestImagePipeline(unittest.TestCase):
    """Tests covering process_image_upload() and shared face-analysis helpers."""

    def test_empty_image_upload_does_not_crash(self):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.file_uploader[0].upload("empty.png", b"", "image/png").run()
        self.assertFalse(at.exception)
        self.assertTrue(at.file_uploader)

    def test_corrupt_image_bytes_show_decode_error(self):
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.file_uploader[0].upload("corrupt.png", b"not-a-valid-png", "image/png").run()
        _click_analyze(at)
        self.assertFalse(at.exception)
        self.assertTrue(
            any("Could not read" in err.value for err in at.error)
        )

    def test_image_decode_exception_is_handled_safely(self):
        with patch("cv2.imdecode", side_effect=RuntimeError("mock decode error")):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("boom.png", _make_png_bytes(), "image/png").run()
            _click_analyze(at)
        self.assertFalse(at.exception)
        self.assertTrue(
            any("Could not decode" in err.value for err in at.error)
        )

    def test_image_face_detection_exception_is_handled_safely(self):
        with patch("utils.face_detection.detect_faces", side_effect=RuntimeError("detector boom")):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("img.png", _make_png_bytes(), "image/png").run()
            _click_analyze(at)
        self.assertFalse(at.exception)
        self.assertTrue(
            any("Face detection failed" in err.value for err in at.error)
        )

    def test_image_with_no_detected_faces_shows_warning(self):
        annotated = _make_face(120)
        with patch("utils.face_detection.detect_faces", return_value=(annotated, [])):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("blank.png", _make_png_bytes(), "image/png").run()
            _click_analyze(at)
        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertTrue(
            any("No faces detected in this frame." in item.value for item in at.info)
        )

    def test_image_with_single_detected_face(self):
        annotated = _make_face(100)
        face_one = _make_face(40)
        mock_results = [
            {"label": "Real", "score": 0.85},
            {"label": "Fake", "score": 0.15},
        ]

        with patch("utils.face_detection.detect_faces", return_value=(annotated, [face_one])), \
             patch("utils.deepfake_classifier.classify_face", return_value=mock_results) as mock_classify:
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("one_face.png", _make_png_bytes(), "image/png").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        mock_classify.assert_called_once()
        self.assertEqual(
            [(m.label, m.value) for m in at.metric if m.label not in ("Faces detected", "Sampled frames")],
            [
                ("Predicted label", "Real"),
                ("Real score", "85.00%"),
                ("Fake score", "15.00%"),
            ],
        )
        self.assertEqual(
            [(p.value, p.text) for p in at.progress],
            [
                (85, "Real score: 85.00%"),
                (15, "Fake score: 15.00%"),
            ],
        )

    def test_image_with_multiple_faces_classifies_each_separately(self):
        annotated = _make_face(100)
        face_one = _make_face(20)
        face_two = _make_face(220)
        seen_means = []

        def fake_classify(face):
            mean_val = int(face.mean())
            seen_means.append(mean_val)
            if mean_val < 100:
                return [{"label": "Real", "score": 0.91}, {"label": "Fake", "score": 0.09}]
            return [{"label": "Fake", "score": 0.84}, {"label": "Real", "score": 0.16}]

        with patch("utils.face_detection.detect_faces", return_value=(annotated, [face_one, face_two])), \
             patch("utils.deepfake_classifier.classify_face", side_effect=fake_classify):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("two_faces.png", _make_png_bytes(), "image/png").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(seen_means, [20, 220])
        self.assertEqual(
            [(m.label, m.value) for m in at.metric if m.label not in ("Faces detected", "Sampled frames")],
            [
                ("Predicted label", "Real"),
                ("Real score", "91.00%"),
                ("Fake score", "9.00%"),
                ("Predicted label", "Fake"),
                ("Real score", "16.00%"),
                ("Fake score", "84.00%"),
            ],
        )
        self.assertEqual(len(at.progress), 4)

    def test_image_classification_failures_are_isolated_per_face(self):
        annotated = _make_face(100)
        face_one = _make_face(20)
        face_two = _make_face(120)
        face_three = _make_face(220)

        def fake_classify(face):
            mean_val = int(face.mean())
            if mean_val < 60:
                return []
            if mean_val < 180:
                raise RuntimeError("inference glitch")
            return [{"label": "Real", "score": 0.77}, {"label": "Fake", "score": 0.23}]

        with patch("utils.face_detection.detect_faces", return_value=(annotated, [face_one, face_two, face_three])), \
             patch("utils.deepfake_classifier.classify_face", side_effect=fake_classify):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("three_faces.png", _make_png_bytes(), "image/png").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 2)
        self.assertIn("Face 1:", at.error[0].value)
        self.assertIn("Face 2:", at.error[1].value)
        self.assertEqual(
            [(m.label, m.value) for m in at.metric if m.label not in ("Faces detected", "Sampled frames")],
            [
                ("Predicted label", "Real"),
                ("Real score", "77.00%"),
                ("Fake score", "23.00%"),
            ],
        )
        self.assertEqual(len(at.progress), 2)

    def test_image_single_label_output_renders_na_without_crashing(self):
        annotated = _make_face(100)
        face_one = _make_face(50)

        with patch("utils.face_detection.detect_faces", return_value=(annotated, [face_one])), \
             patch("utils.deepfake_classifier.classify_face", return_value=[{"label": "Real", "score": 0.8}]):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("single_label.png", _make_png_bytes(), "image/png").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(
            [(m.label, m.value) for m in at.metric if m.label not in ("Faces detected", "Sampled frames")],
            [
                ("Predicted label", "Real"),
                ("Real score", "80.00%"),
                ("Fake score", "N/A"),
            ],
        )
        self.assertEqual(len(at.progress), 1)
        self.assertTrue(
            any("Fake score: Not returned by the model." in c.value for c in at.caption)
        )


class TestVideoPipeline(unittest.TestCase):
    """Tests covering process_video_upload() and temporary file cleanup."""

    def test_empty_video_upload_shows_error_without_extracting(self):
        with patch("utils.video_processing.extract_frames") as mock_extract:
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("empty.mp4", b"", "video/mp4").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        mock_extract.assert_not_called()
        self.assertTrue(any("empty" in err.value.lower() for err in at.error))

    def test_video_with_no_extracted_frames_errors_and_cleans_temp_file(self):
        temp_paths = []

        def fake_extract(path):
            temp_paths.append(path)
            self.assertTrue(os.path.exists(path))
            return []

        with patch("utils.video_processing.extract_frames", side_effect=fake_extract):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("empty_frames.mp4", b"fake-video-bytes", "video/mp4").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        self.assertTrue(
            any("No frames could be extracted" in err.value for err in at.error)
        )
        self.assertEqual(len(temp_paths), 1)
        self.assertFalse(os.path.exists(temp_paths[0]))

    def test_video_extraction_error_shows_error_and_cleans_temp_file(self):
        temp_paths = []

        def fake_extract(path):
            temp_paths.append(path)
            self.assertTrue(os.path.exists(path))
            raise RuntimeError("mock extraction failure")

        with patch("utils.video_processing.extract_frames", side_effect=fake_extract):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("broken.mp4", b"fake-video-bytes", "video/mp4").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        self.assertTrue(
            any("Could not process the uploaded video" in err.value for err in at.error)
        )
        self.assertEqual(len(temp_paths), 1)
        self.assertFalse(os.path.exists(temp_paths[0]))

    def test_video_with_frames_and_no_detected_faces(self):
        frame_one = _make_face(100)
        frame_two = _make_face(150)
        temp_paths = []

        def fake_extract(path):
            temp_paths.append(path)
            return [frame_one, frame_two]

        with patch("utils.video_processing.extract_frames", side_effect=fake_extract), \
             patch("utils.face_detection.detect_faces", return_value=(frame_one, [])), \
             patch("utils.deepfake_classifier.classify_face") as mock_classify:
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("no_faces.mp4", b"fake-video-bytes", "video/mp4").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        mock_classify.assert_not_called()
        no_face_messages = [
            item.value for item in at.info
            if "No faces detected in this frame." in item.value
        ]
        self.assertEqual(len(no_face_messages), 1)
        self.assertEqual(at.session_state["frame_index"], 0)
        self.assertEqual(len(at.session_state["analysis"]["frames"]), 2)
        self.assertEqual(len(temp_paths), 1)
        self.assertFalse(os.path.exists(temp_paths[0]))

    def test_video_with_detected_faces_renders_shared_cards_and_cleans_temp_file(self):
        frame_one = _make_face(100)
        face_one = _make_face(30)
        face_two = _make_face(210)
        temp_paths = []

        def fake_extract(path):
            temp_paths.append(path)
            return [frame_one]

        def fake_classify(face):
            if int(face.mean()) < 100:
                return [{"label": "Real", "score": 0.72}, {"label": "Fake", "score": 0.28}]
            return [{"label": "Fake", "score": 0.88}, {"label": "Real", "score": 0.12}]

        with patch("utils.video_processing.extract_frames", side_effect=fake_extract), \
             patch("utils.face_detection.detect_faces", return_value=(frame_one, [face_one, face_two])), \
             patch("utils.deepfake_classifier.classify_face", side_effect=fake_classify):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("faces.mp4", b"fake-video-bytes", "video/mp4").run()
            _click_analyze(at)

        self.assertFalse(at.exception)
        self.assertFalse(at.error)
        self.assertEqual(
            [(m.label, m.value) for m in at.metric if m.label not in ("Faces detected", "Sampled frames")],
            [
                ("Predicted label", "Real"),
                ("Real score", "72.00%"),
                ("Fake score", "28.00%"),
                ("Predicted label", "Fake"),
                ("Real score", "12.00%"),
                ("Fake score", "88.00%"),
            ],
        )
        self.assertEqual(len(at.progress), 5)
        self.assertEqual(len(temp_paths), 1)
        self.assertFalse(os.path.exists(temp_paths[0]))

    def test_video_frame_and_classification_errors_are_isolated(self):
        frame_bad_detect = _make_face(20)
        frame_mixed_faces = _make_face(120)
        frame_no_faces = _make_face(220)
        face_ok = _make_face(40)
        face_nan = _make_face(140)
        face_boom = _make_face(240)
        temp_paths = []

        def fake_extract(path):
            temp_paths.append(path)
            return [frame_bad_detect, frame_mixed_faces, frame_no_faces]

        def fake_detect(frame):
            mean_val = int(frame.mean())
            if mean_val < 60:
                raise RuntimeError("frame detect failure")
            if mean_val < 180:
                return frame, [face_ok, face_nan, face_boom]
            return frame, []

        def fake_classify(face):
            mean_val = int(face.mean())
            if mean_val < 80:
                return [{"label": "Fake", "score": 0.9}, {"label": "Real", "score": 0.1}]
            if mean_val < 180:
                return [{"label": "Real", "score": float("nan")}]
            raise RuntimeError("model error")

        with patch("utils.video_processing.extract_frames", side_effect=fake_extract), \
             patch("utils.face_detection.detect_faces", side_effect=fake_detect), \
             patch("utils.deepfake_classifier.classify_face", side_effect=fake_classify):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            at.file_uploader[0].upload("mixed.mp4", b"fake-video-bytes", "video/mp4").run()
            _click_analyze(at)

        self.assertFalse(at.exception)

        # Only the selected frame is rendered in the inspector.
        self.assertEqual(len(at.error), 1)
        self.assertIn("Frame 1: Face detection failed", at.error[0].value)
        self.assertIn(("Sampled frames", "3"), [(m.label, m.value) for m in at.metric])

        # All frames are still analyzed and retained in session state.
        analyzed_frames = at.session_state["analysis"]["frames"]
        self.assertEqual(len(analyzed_frames), 3)
        self.assertIn("Frame 1: Face detection failed", analyzed_frames[0]["detection_error"])
        self.assertIsNone(analyzed_frames[1]["detection_error"])
        self.assertEqual(len(analyzed_frames[1]["faces"]), 3)
        self.assertTrue(analyzed_frames[1]["faces"][1]["error"])
        self.assertTrue(analyzed_frames[1]["faces"][2]["error"])
        self.assertIsNone(analyzed_frames[2]["detection_error"])
        self.assertEqual(len(analyzed_frames[2]["faces"]), 0)
        self.assertEqual(len(temp_paths), 1)
        self.assertFalse(os.path.exists(temp_paths[0]))


if __name__ == "__main__":
    unittest.main()

"""Automated regression tests for utils.deepfake_classifier."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from utils.deepfake_classifier import (
    _validate_predictions,
    classify_face,
    get_prediction_breakdown,
    get_top_prediction,
)


class TestClassifyFace(unittest.TestCase):
    """Tests for input validation, BGR-to-RGB conversion, and mocked inference."""

    def test_rejects_none_input(self):
        with self.assertRaises(ValueError):
            classify_face(None)

    def test_rejects_empty_array(self):
        with self.assertRaises(ValueError):
            classify_face(np.array([], dtype=np.uint8))

    def test_rejects_grayscale_2d_input(self):
        gray_image = np.zeros((32, 32), dtype=np.uint8)
        with self.assertRaises(ValueError):
            classify_face(gray_image)

    def test_rejects_four_channel_input(self):
        bgra_image = np.zeros((32, 32, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            classify_face(bgra_image)

    def test_valid_bgr_converts_to_rgb_and_uses_mocked_classifier(self):
        # Distinct B, G, R values make channel ordering easy to verify
        bgr_image = np.full((16, 16, 3), (10, 20, 30), dtype=np.uint8)
        expected_results = [
            {"label": "Real", "score": 0.85},
            {"label": "Fake", "score": 0.15},
        ]

        mock_detector = MagicMock(return_value=expected_results)

        with patch("utils.deepfake_classifier.pipeline") as mock_pipeline, \
             patch("utils.deepfake_classifier.load_classifier", return_value=mock_detector) as mock_load:
            results = classify_face(bgr_image)

        self.assertEqual(results, expected_results)
        mock_pipeline.assert_not_called()
        mock_load.assert_called_once()
        mock_detector.assert_called_once()

        passed_image = mock_detector.call_args.args[0]
        self.assertIsInstance(passed_image, Image.Image)
        self.assertEqual(passed_image.mode, "RGB")
        # BGR (10, 20, 30) must become RGB (30, 20, 10)
        self.assertEqual(passed_image.getpixel((0, 0)), (30, 20, 10))


class TestValidatePredictions(unittest.TestCase):
    """Tests for _validate_predictions()."""

    def test_valid_predictions_are_cleaned(self):
        raw = [
            {"label": "  Real  ", "score": np.float32(0.75)},
            {"label": "Fake", "score": 0.25},
        ]
        cleaned = _validate_predictions(raw)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0]["label"], "Real")
        self.assertIs(type(cleaned[0]["score"]), float)
        self.assertAlmostEqual(cleaned[0]["score"], 0.75, places=6)
        self.assertEqual(cleaned[1], {"label": "Fake", "score": 0.25})

    def test_accepts_boundary_scores_and_numpy_float64(self):
        raw = [
            {"label": "Fake", "score": np.float64(0.0)},
            {"label": "Real", "score": np.float64(1.0)},
        ]
        cleaned = _validate_predictions(raw)
        self.assertEqual(
            cleaned,
            [
                {"label": "Fake", "score": 0.0},
                {"label": "Real", "score": 1.0},
            ],
        )

    def test_filters_out_malformed_entries_when_valid_entry_exists(self):
        raw = [
            None,
            "bad-entry",
            {},
            {"label": "", "score": 0.9},
            {"label": "Real", "score": "0.8"},
            {"label": "Fake", "score": True},
            {"label": "Fake", "score": 0.6},
        ]
        cleaned = _validate_predictions(raw)
        self.assertEqual(cleaned, [{"label": "Fake", "score": 0.6}])

    def test_rejects_empty_and_non_sequence_inputs(self):
        for bad_input in ([], (), None, "Real", 123, {"label": "Real", "score": 0.9}):
            with self.subTest(bad_input=bad_input):
                with self.assertRaises(ValueError):
                    _validate_predictions(bad_input)

    def test_rejects_all_invalid_entries(self):
        invalid_cases = [
            [None],
            [{}],
            [{"label": "Real"}],
            [{"score": 0.5}],
            [{"label": "   ", "score": 0.5}],
            [{"label": 123, "score": 0.5}],
            [{"label": "Real", "score": "high"}],
            [{"label": "Real", "score": None}],
            [{"label": "Real", "score": True}],
            [{"label": "Real", "score": False}],
            [{"label": "Real", "score": float("nan")}],
            [{"label": "Real", "score": float("inf")}],
            [{"label": "Real", "score": float("-inf")}],
            [{"label": "Real", "score": -0.01}],
            [{"label": "Real", "score": 1.01}],
        ]
        for case in invalid_cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    _validate_predictions(case)


class TestGetTopPrediction(unittest.TestCase):
    """Tests for get_top_prediction()."""

    def test_selects_highest_scoring_prediction(self):
        self.assertEqual(
            get_top_prediction([
                {"label": "Real", "score": 0.92},
                {"label": "Fake", "score": 0.08},
            ]),
            {"label": "Real", "score": 0.92},
        )
        self.assertEqual(
            get_top_prediction([
                {"label": "Real", "score": 0.14},
                {"label": "Fake", "score": 0.86},
            ]),
            {"label": "Fake", "score": 0.86},
        )

    def test_handles_single_valid_prediction(self):
        self.assertEqual(
            get_top_prediction([{"label": "Real", "score": 0.7}]),
            {"label": "Real", "score": 0.7},
        )

    def test_handles_numpy_float_score(self):
        result = get_top_prediction([
            {"label": "  Fake  ", "score": np.float32(0.8)},
            {"label": "Real", "score": np.float32(0.2)},
        ])
        self.assertEqual(result["label"], "Fake")
        self.assertIs(type(result["score"]), float)
        self.assertAlmostEqual(result["score"], 0.8, places=6)

    def test_exact_tie_returns_first_matching_label(self):
        # Current implementation uses max(), which deterministically returns
        # the first item that achieves the highest score.
        self.assertEqual(
            get_top_prediction([
                {"label": "Fake", "score": 0.5},
                {"label": "Real", "score": 0.5},
            ]),
            {"label": "Fake", "score": 0.5},
        )
        self.assertEqual(
            get_top_prediction([
                {"label": "Real", "score": 0.5},
                {"label": "Fake", "score": 0.5},
            ]),
            {"label": "Real", "score": 0.5},
        )

    def test_rejects_empty_and_malformed_inputs(self):
        for bad_input in ([], None, "invalid", [{}], [{"label": "", "score": 0.9}]):
            with self.subTest(bad_input=bad_input):
                with self.assertRaises(ValueError):
                    get_top_prediction(bad_input)

    def test_rejects_invalid_scores(self):
        bad_scores = [float("nan"), float("inf"), float("-inf"), -0.1, 1.5, True, "0.8"]
        for score in bad_scores:
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    get_top_prediction([{"label": "Real", "score": score}])


class TestGetPredictionBreakdown(unittest.TestCase):
    """Tests for get_prediction_breakdown()."""

    def test_real_winning(self):
        result = get_prediction_breakdown([
            {"label": "Real", "score": 0.82},
            {"label": "Fake", "score": 0.18},
        ])
        self.assertEqual(
            result,
            {
                "label": "Real",
                "score": 0.82,
                "real_score": 0.82,
                "fake_score": 0.18,
            },
        )

    def test_fake_winning(self):
        result = get_prediction_breakdown([
            {"label": "Real", "score": 0.22},
            {"label": "Fake", "score": 0.78},
        ])
        self.assertEqual(
            result,
            {
                "label": "Fake",
                "score": 0.78,
                "real_score": 0.22,
                "fake_score": 0.78,
            },
        )

    def test_single_label_predictions(self):
        self.assertEqual(
            get_prediction_breakdown([{"label": "Real", "score": 0.9}]),
            {
                "label": "Real",
                "score": 0.9,
                "real_score": 0.9,
                "fake_score": None,
            },
        )
        self.assertEqual(
            get_prediction_breakdown([{"label": "Fake", "score": 0.65}]),
            {
                "label": "Fake",
                "score": 0.65,
                "real_score": None,
                "fake_score": 0.65,
            },
        )

    def test_duplicate_labels_keep_highest_score(self):
        result = get_prediction_breakdown([
            {"label": "Real", "score": 0.30},
            {"label": "Real", "score": 0.60},
            {"label": "Fake", "score": 0.40},
        ])
        self.assertEqual(
            result,
            {
                "label": "Real",
                "score": 0.60,
                "real_score": 0.60,
                "fake_score": 0.40,
            },
        )

    def test_case_insensitive_labels_are_normalized(self):
        result = get_prediction_breakdown([
            {"label": "real", "score": np.float32(0.3)},
            {"label": "FAKE", "score": np.float32(0.7)},
        ])
        self.assertEqual(result["label"], "Fake")
        self.assertIs(type(result["real_score"]), float)
        self.assertIs(type(result["fake_score"]), float)
        self.assertAlmostEqual(result["score"], 0.7, places=6)
        self.assertAlmostEqual(result["real_score"], 0.3, places=6)
        self.assertAlmostEqual(result["fake_score"], 0.7, places=6)

    def test_invalid_and_empty_inputs_raise_value_error(self):
        invalid_cases = [
            [],
            None,
            "Real",
            [{}],
            [{"label": "Real", "score": float("nan")}],
            [{"label": "Fake", "score": -0.2}],
            [{"label": "Real", "score": 1.2}],
        ]
        for case in invalid_cases:
            with self.subTest(case=case):
                with self.assertRaises(ValueError):
                    get_prediction_breakdown(case)

    def test_unknown_only_label_raises_value_error(self):
        with self.assertRaises(ValueError):
            get_prediction_breakdown([{"label": "Unknown", "score": 0.9}])

    def test_unknown_label_is_ignored_when_real_or_fake_present(self):
        # Current implementation filters to Real/Fake only before picking the winner.
        result = get_prediction_breakdown([
            {"label": "Other", "score": 0.95},
            {"label": "Real", "score": 0.40},
            {"label": "Fake", "score": 0.60},
        ])
        self.assertEqual(
            result,
            {
                "label": "Fake",
                "score": 0.60,
                "real_score": 0.40,
                "fake_score": 0.60,
            },
        )


if __name__ == "__main__":
    unittest.main()

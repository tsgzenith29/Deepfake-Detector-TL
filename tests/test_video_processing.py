"""Automated regression tests for utils.video_processing."""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from utils.video_processing import extract_frames


def _create_synthetic_video(video_path, num_frames=10, width=64, height=64, fps=5.0):
    """Write a small synthetic MP4 where each frame has a distinct intensity."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open mp4v codec.")
    try:
        for index in range(num_frames):
            # Step brightness by 25 so sampled frame order can be verified
            value = (index * 25) % 256
            frame = np.full((height, width, 3), value, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


class TestExtractFramesValidation(unittest.TestCase):
    """Tests for invalid paths and argument validation."""

    def test_rejects_empty_and_none_video_path(self):
        for bad_path in ("", None):
            with self.subTest(bad_path=bad_path):
                with self.assertRaises(ValueError):
                    extract_frames(bad_path)

    def test_rejects_non_positive_frame_interval(self):
        for bad_interval in (0, -1, -30):
            with self.subTest(frame_interval=bad_interval):
                with self.assertRaises(ValueError):
                    extract_frames("unused.mp4", frame_interval=bad_interval)

    def test_rejects_non_positive_max_frames(self):
        for bad_max in (0, -1, -10):
            with self.subTest(max_frames=bad_max):
                with self.assertRaises(ValueError):
                    extract_frames("unused.mp4", max_frames=bad_max)

    def test_returns_empty_list_for_nonexistent_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = os.path.join(temp_dir, "does_not_exist.mp4")
            self.assertEqual(extract_frames(missing_path), [])

    def test_returns_empty_list_for_corrupt_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corrupt_path = os.path.join(temp_dir, "corrupt.mp4")
            with open(corrupt_path, "wb") as handle:
                handle.write(b"not a real video file")

            frames = extract_frames(corrupt_path)
            self.assertEqual(frames, [])

            # Confirm file handle is released so deletion succeeds on Windows
            os.remove(corrupt_path)
            self.assertFalse(os.path.exists(corrupt_path))


class TestExtractFramesSyntheticVideo(unittest.TestCase):
    """Tests using a temporary synthetic MP4 video."""

    def test_samples_frames_according_to_frame_interval(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "synthetic.mp4")
            _create_synthetic_video(video_path, num_frames=10, width=64, height=64)

            # Frames 0, 3, 6, 9 should be kept from a 10-frame video
            frames = extract_frames(video_path, frame_interval=3, max_frames=10)

            self.assertEqual(len(frames), 4)
            expected_values = [0, 75, 150, 225]
            for frame, expected in zip(frames, expected_values):
                self.assertIsInstance(frame, np.ndarray)
                self.assertEqual(frame.shape, (64, 64, 3))
                self.assertEqual(frame.dtype, np.uint8)
                # Allow small tolerance for lossy mp4v encoding
                self.assertAlmostEqual(float(frame.mean()), expected, delta=15.0)

            # Confirm handle was released cleanly
            os.remove(video_path)
            self.assertFalse(os.path.exists(video_path))

    def test_max_frames_limits_returned_frames(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "synthetic.mp4")
            _create_synthetic_video(video_path, num_frames=10, width=64, height=64)

            # Without max_frames limit, indices 0, 2, 4, 6, 8 (5 frames) match
            frames = extract_frames(video_path, frame_interval=2, max_frames=3)

            self.assertEqual(len(frames), 3)
            expected_values = [0, 50, 100]
            for frame, expected in zip(frames, expected_values):
                self.assertEqual(frame.shape, (64, 64, 3))
                self.assertAlmostEqual(float(frame.mean()), expected, delta=15.0)

    def test_returned_frames_are_valid_three_channel_numpy_arrays(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "synthetic.mp4")
            _create_synthetic_video(video_path, num_frames=5, width=48, height=32)

            frames = extract_frames(video_path, frame_interval=1, max_frames=5)

            self.assertEqual(len(frames), 5)
            for frame in frames:
                self.assertIsInstance(frame, np.ndarray)
                self.assertEqual(frame.ndim, 3)
                self.assertEqual(frame.shape, (32, 48, 3))
                self.assertGreater(frame.size, 0)


class TestVideoCaptureRelease(unittest.TestCase):
    """Tests confirming cv2.VideoCapture.release() is always called."""

    def test_releases_capture_when_video_fails_to_open(self):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False

        with patch("utils.video_processing.cv2.VideoCapture", return_value=mock_cap):
            frames = extract_frames("unopenable.mp4")

        self.assertEqual(frames, [])
        mock_cap.read.assert_not_called()
        mock_cap.release.assert_called_once()

    def test_releases_capture_after_normal_completion(self):
        dummy_frame = np.zeros((16, 16, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = [
            (True, dummy_frame),
            (True, dummy_frame),
            (False, None),
        ]

        with patch("utils.video_processing.cv2.VideoCapture", return_value=mock_cap):
            frames = extract_frames("ok.mp4", frame_interval=1, max_frames=5)

        self.assertEqual(len(frames), 2)
        mock_cap.release.assert_called_once()

    def test_releases_capture_when_read_raises_exception(self):
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.side_effect = RuntimeError("mock read failure")

        with patch("utils.video_processing.cv2.VideoCapture", return_value=mock_cap):
            with self.assertRaises(RuntimeError):
                extract_frames("broken.mp4", frame_interval=1, max_frames=5)

        mock_cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()

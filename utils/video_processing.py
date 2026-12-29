
import cv2


def extract_frames(video_path, frame_interval=30, max_frames=30):
    """
    Extract sampled frames from a video file using OpenCV.

    Args:
        video_path (str): Path to the video file on disk.
        frame_interval (int): Keep one frame every N frames (must be > 0).
        max_frames (int): Maximum number of frames to return (must be > 0).

    Returns:
        list: Extracted BGR video frames as NumPy arrays.
    """
    if not video_path:
        raise ValueError("A valid video path is required.")

    if frame_interval <= 0 or max_frames <= 0:
        raise ValueError("frame_interval and max_frames must be positive.")

    cap = cv2.VideoCapture(video_path)
    frames = []
    frame_count = 0

    try:
        # Return an empty list if OpenCV could not open the video file
        if not cap.isOpened():
            return frames

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Save one frame every `frame_interval` frames
            if frame_count % frame_interval == 0:
                frames.append(frame)

            frame_count += 1

            # Stop once the maximum number of sampled frames is reached
            if len(frames) >= max_frames:
                break
    finally:
        # Always release the video handle so temporary files can be deleted
        cap.release()

    return frames

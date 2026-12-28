
import cv2

def extract_frames(video_path, frame_interval=30, max_frames=30):

    cap = cv2.VideoCapture(video_path)

    frames = []
    frame_count = 0

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        if frame_count % frame_interval == 0:
            frames.append(frame)

        frame_count += 1

        if len(frames) >= max_frames:
            break

    cap.release()

    return frames


import cv2
from utils.video_processing import extract_frames

video_path = "test_video.mp4"

frames = extract_frames(video_path)

print("Total frames extracted:", len(frames))

if len(frames) > 0:
    cv2.imwrite("extracted_frame.jpg", frames[0])
    print("First frame saved successfully!")
else:
    print("No frames extracted. Check the video path.")

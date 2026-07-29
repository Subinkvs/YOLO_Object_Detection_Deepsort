"""
Real-Time Object Detection and Multi-Object Tracking using YOLOv8 and DeepSORT.

This script performs object detection on a video using the YOLOv8 object
detector and tracks detected objects across consecutive frames using the
DeepSORT tracking algorithm.

Workflow:
    1. Load an input video.
    2. Perform object detection using YOLOv8.
    3. Filter detections based on confidence score.
    4. Pass detections to the DeepSORT tracker.
    5. Draw bounding boxes with unique tracking IDs.
    6. Save the processed video to disk.

Dependencies:
    - OpenCV
    - Ultralytics YOLOv8
    - DeepSORT
"""

import os
import random

import cv2
from ultralytics import YOLO

from tracker import Tracker


# ---------------------------------------------------------------------
# Input and Output Video Paths
# ---------------------------------------------------------------------

video_path = os.path.join('.', 'data', 'people.mp4')
video_out_path = os.path.join('.', 'out.mp4')


# ---------------------------------------------------------------------
# Initialize Video Capture
# ---------------------------------------------------------------------

cap = cv2.VideoCapture(video_path)

# Read the first frame to obtain video dimensions.
ret, frame = cap.read()


# ---------------------------------------------------------------------
# Initialize Video Writer
# ---------------------------------------------------------------------

cap_out = cv2.VideoWriter(
    video_out_path,
    cv2.VideoWriter_fourcc(*'MP4V'),
    cap.get(cv2.CAP_PROP_FPS),
    (frame.shape[1], frame.shape[0])
)


# ---------------------------------------------------------------------
# Load YOLOv8 Model
# ---------------------------------------------------------------------

# Load the pretrained YOLOv8 Nano model.
model = YOLO("yolov8n.pt")


# ---------------------------------------------------------------------
# Initialize DeepSORT Tracker
# ---------------------------------------------------------------------

tracker = Tracker()


# ---------------------------------------------------------------------
# Generate Random Colors for Track IDs
# ---------------------------------------------------------------------

# Each tracked object is displayed using a unique colour.
colors = [
    (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255)
    )
    for _ in range(10)
]


# Minimum confidence required to accept a detection.
detection_threshold = 0.5


# ---------------------------------------------------------------------
# Process Video Frame-by-Frame
# ---------------------------------------------------------------------

while ret:

    # Perform object detection on the current frame.
    results = model(frame)

    for result in results:

        detections = []

        # -------------------------------------------------------------
        # Extract Bounding Boxes
        # -------------------------------------------------------------
        for r in result.boxes.data.tolist():

            x1, y1, x2, y2, score, class_id = r

            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)
            class_id = int(class_id)

            # Keep only high-confidence detections.
            if score > detection_threshold:
                detections.append(
                    [x1, y1, x2, y2, score]
                )

        # -------------------------------------------------------------
        # Update DeepSORT Tracker
        # -------------------------------------------------------------
        tracker.update(frame, detections)

        # -------------------------------------------------------------
        # Draw Tracking Results
        # -------------------------------------------------------------
        for track in tracker.tracks:

            bbox = track.bbox
            x1, y1, x2, y2 = bbox

            track_id = track.track_id

            cv2.rectangle(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                colors[track_id % len(colors)],
                3
            )

            # Display tracking ID above the bounding box.
            cv2.putText(
                frame,
                f"ID: {track_id}",
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                colors[track_id % len(colors)],
                2
            )

    # Write processed frame to output video.
    cap_out.write(frame)

    # Read the next frame.
    ret, frame = cap.read()


# ---------------------------------------------------------------------
# Release Resources
# ---------------------------------------------------------------------

cap.release()
cap_out.release()
cv2.destroyAllWindows()

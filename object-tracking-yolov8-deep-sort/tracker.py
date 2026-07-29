from deep_sort.deep_sort.tracker import Tracker as DeepSortTracker
from deep_sort.tools import generate_detections as gdet
from deep_sort.deep_sort import nn_matching
from deep_sort.deep_sort.detection import Detection
import numpy as np


class Tracker:
    """
    Wrapper class for the DeepSORT multi-object tracking algorithm.

    This class initializes the DeepSORT tracker along with the appearance
    feature encoder. It receives object detections from an object detector
    (e.g., YOLO), extracts appearance features, updates object tracks, and
    maintains a list of active tracked objects.

    Attributes:
        tracker (DeepSortTracker):
            DeepSORT tracker responsible for object association.

        encoder (callable):
            Feature encoder that extracts appearance embeddings from
            detected objects.

        tracks (list[Track]):
            List of currently active tracked objects.
    """

    tracker = None
    encoder = None
    tracks = None

    def __init__(self):
        """
        Initialize the DeepSORT tracker.

        Loads the appearance feature encoder (MARS model), configures the
        cosine distance metric used for data association, and creates the
        DeepSORT tracker instance.
        """
        max_cosine_distance = 0.4
        nn_budget = None

        encoder_model_filename = 'model_data/mars-small128.pb'

        metric = nn_matching.NearestNeighborDistanceMetric(
            "cosine",
            max_cosine_distance,
            nn_budget
        )

        self.tracker = DeepSortTracker(metric)
        self.encoder = gdet.create_box_encoder(
            encoder_model_filename,
            batch_size=1
        )

    def update(self, frame, detections):
        """
        Update the tracker using the current video frame and object detections.

        This method performs the following operations:
            1. Converts bounding boxes into DeepSORT format.
            2. Extracts appearance features using the encoder.
            3. Creates Detection objects.
            4. Predicts existing track locations.
            5. Associates detections with existing tracks.
            6. Updates the active track list.

        Args:
            frame (numpy.ndarray):
                Current video frame.

            detections (list):
                List of detected objects in the format:
                [x1, y1, x2, y2, confidence]

        Returns:
            None
        """
        if len(detections) == 0:
            self.tracker.predict()
            self.tracker.update([])
            self.update_tracks()
            return

        bboxes = np.asarray([d[:-1] for d in detections])
        bboxes[:, 2:] = bboxes[:, 2:] - bboxes[:, 0:2]
        scores = [d[-1] for d in detections]

        features = self.encoder(frame, bboxes)

        dets = []
        for bbox_id, bbox in enumerate(bboxes):
            dets.append(
                Detection(
                    bbox,
                    scores[bbox_id],
                    features[bbox_id]
                )
            )

        self.tracker.predict()
        self.tracker.update(dets)

        self.update_tracks()

    def update_tracks(self):
        """
        Generate the list of confirmed active tracks.

        Iterates through all DeepSORT tracks and keeps only tracks that:

        - are confirmed by the tracker
        - have been updated recently

        Each valid track is converted into a Track object containing its
        unique ID and bounding box.

        Returns:
            None
        """
        tracks = []

        for track in self.tracker.tracks:

            if not track.is_confirmed() or track.time_since_update > 1:
                continue

            bbox = track.to_tlbr()
            track_id = track.track_id

            tracks.append(
                Track(track_id, bbox)
            )

        self.tracks = tracks


class Track:
    """
    Represents a single tracked object.

    Stores the unique tracking ID assigned by DeepSORT along with the
    object's current bounding box coordinates.

    Attributes:
        track_id (int):
            Unique identifier assigned by the tracker.

        bbox (numpy.ndarray):
            Bounding box coordinates in
            [x1, y1, x2, y2] format.
    """

    track_id = None
    bbox = None

    def __init__(self, id, bbox):
        """
        Initialize a tracked object.

        Args:
            id (int):
                Unique ID assigned by DeepSORT.

            bbox (numpy.ndarray):
                Bounding box coordinates in
                [x1, y1, x2, y2] format.
        """
        self.track_id = id
        self.bbox = bbox

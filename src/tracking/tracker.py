"""Feed detections from either inference backend into the same tracker."""

from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.utils import matching
from ultralytics.utils import IterableSimpleNamespace, YAML
from ultralytics.utils.checks import check_yaml
from ultralytics.utils.ops import clip_boxes

from src.inference.types import Detection


ROAD_VEHICLES = {"car", "bus", "truck"}
MAX_OCCLUSION_FRAMES = 12
OBSERVATION_MAX_AGE = 19
REACQUISITION_IOU = 0.55


class VisibleByteTracker(BYTETracker):
    def __init__(self, args, vehicle_classes):
        super().__init__(args)
        self.vehicle_classes = vehicle_classes
        self.observations = defaultdict(lambda: deque(maxlen=6))

    def update(self, results, img=None, **kwargs):
        self.frame_shape = results.orig_shape
        tracks = super().update(results, img, **kwargs)
        for row in tracks:
            track_id, score, label, detection_index = row[4:]
            if int(label) in self.vehicle_classes and score >= self.args.new_track_thresh:
                box = results.xyxy[int(detection_index)].copy()
                self.observations[int(track_id)].append((self.frame_id, box))
        expired = [track_id for track_id, history in self.observations.items()
                   if self.frame_id - history[-1][0] > OBSERVATION_MAX_AGE]
        for track_id in expired:
            del self.observations[track_id]
        return tracks

    def get_dists(self, tracks, detections):
        if not tracks or not detections:
            return super().get_dists(tracks, detections)
        # A vehicle leaving the frame can have a predicted box extending outside it.
        predicted = clip_boxes(np.array([track.xyxy for track in tracks]), self.frame_shape)
        distances = matching.iou_distance(list(predicted), [det.xyxy for det in detections])
        return matching.fuse_score(distances, detections) if self.args.fuse_score else distances

    def _post_first_association(self, strack_pool, detections, u_track, u_detection, activated, refind):
        # A partial box can pull the Kalman prediction off the vehicle. Recover
        # unmatched vehicles using trusted observations from before the overlap.
        candidates = [i for i in u_detection if detections[i].cls in self.vehicle_classes]
        lost = []
        histories = []
        for i in u_track:
            track = strack_pool[i]
            if track.state != TrackState.Lost or self.frame_id - track.end_frame > MAX_OCCLUSION_FRAMES:
                continue
            history = self.observations.get(track.track_id, ())
            boxes = [box for frame_id, box in history if self.frame_id - frame_id <= OBSERVATION_MAX_AGE]
            if len(boxes) >= 3:
                lost.append(i)
                histories.append(boxes)
        if not (candidates and lost):
            return u_track, u_detection

        current_boxes = [detections[i].xyxy for i in candidates]
        eligible = np.array([
            1 - matching.iou_distance(boxes, current_boxes).min(axis=0) >= REACQUISITION_IOU
            for boxes in histories
        ])
        unique = eligible & (eligible.sum(axis=0) == 1) & (eligible.sum(axis=1, keepdims=True) == 1)
        matches = [(lost[i], candidates[j]) for i, j in np.argwhere(unique)]
        if not matches:
            return u_track, u_detection

        self._apply_matches(matches, strack_pool, detections, activated, refind)
        matched_tracks, matched_detections = map(set, zip(*matches))
        return ([i for i in u_track if i not in matched_tracks],
                [i for i in u_detection if i not in matched_detections])

    def reset(self):
        super().reset()
        self.observations.clear()


class Tracker:
    def __init__(self, detector):
        self.detector = detector
        options = YAML.load(check_yaml("bytetrack.yaml"))
        self.low_confidence = options["track_low_thresh"]
        self.road_vehicle_ids = [class_id for class_id, name in detector.names.items() if name in ROAD_VEHICLES]
        self.tracker = VisibleByteTracker(IterableSimpleNamespace(**options), self.road_vehicle_ids)

    def update(self, frame: np.ndarray) -> list[Detection]:
        confidence = self.detector.confidence
        # Weak boxes can maintain an existing track through ByteTrack's second pass.
        self.tracker.args.new_track_thresh = confidence
        self.tracker.args.track_high_thresh = confidence
        rows = self.detector.predict_boxes(frame, confidence=min(self.low_confidence, confidence))
        rows = self.without_duplicate_vehicles(rows)
        tracks = self.tracker.update(Boxes(rows, frame.shape[:2]), frame)
        if len(tracks):
            clip_boxes(tracks[:, :4], frame.shape[:2])
            return [self.detection(row[:4], row[5], row[6], int(row[4])) for row in tracks]
        if any(not track.is_activated for track in self.tracker.tracked_stracks):
            return []
        return [self.detection(row[:4], row[4], row[5]) for row in rows if row[4] >= confidence]

    def without_duplicate_vehicles(self, rows):
        # The same vehicle can be labeled both car and truck after class-wise NMS.
        indices = np.flatnonzero(np.isin(rows[:, 5], self.road_vehicle_ids))
        if len(indices) < 2:
            return rows
        boxes = rows[indices, :4].copy()
        boxes[:, 2:] -= boxes[:, :2]
        kept = cv2.dnn.NMSBoxes(boxes.tolist(), rows[indices, 4].tolist(), 0.0, 0.85)
        keep = np.ones(len(rows), dtype=bool)
        keep[indices] = False
        keep[indices[np.asarray(kept, dtype=np.intp).reshape(-1)]] = True
        return rows[keep]

    def detection(self, coords, score, label, track_id=None):
        label = int(label)
        return Detection(label, str(self.detector.names[label]), float(score), *map(int, coords), track_id)

    def reset(self):
        self.tracker.reset()

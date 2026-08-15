from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from sahi import AutoDetectionModel
    from sahi.predict import get_sliced_prediction

    SAHI_AVAILABLE = True
except ImportError:
    SAHI_AVAILABLE = False

from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

INPUT_VIDEO = "firefly_forest.mp4"
OUTPUT_DIR = Path("outputs")
MODEL_PATH = "best.pt"

# Main outputs
PROCESSED_VIDEO = OUTPUT_DIR / "fireflies_processed.mp4"
PATTERN_DIR = OUTPUT_DIR / "patterns"
PATTERN_METADATA = OUTPUT_DIR / "patterns.json"

# Detection
CONF_THRESHOLD = 0.18
USE_SAHI = True
SAHI_SLICE_SIZE = 768
SAHI_OVERLAP = 0.30
DETECT_EVERY_N_FRAMES = 1

# Tracking
MAX_TRACK_AGE = 12
MAX_TRACK_DISTANCE = 35.0
MIN_TRACK_LENGTH = 3

# Synchrony
SYNC_ENABLED = True
SYNC_SPATIAL_RADIUS = 80.0
SYNC_TEMPORAL_WINDOW = 4
MIN_SYNC_GROUP_SIZE = 2

# Visualization
TRAIL_FADE = 0.88
CONSTELLATION_FADE = 0.985
CONSTELLATION_MAX_DISTANCE = 150.0

# Glow
CORE_RADIUS = 2
GLOW_RADIUS_SMALL = 8
GLOW_RADIUS_LARGE = 18

# Pattern snapshots for future Streamlit dashboard
SAVE_PATTERN_IMAGES = True
MAX_PATTERN_IMAGES = 60
PATTERN_MIN_INTERVAL_FRAMES = 15
PATTERN_WIDTH = 1000
PATTERN_HEIGHT = 700

# Set True if you want a very clean video without the HUD.
CLEAN_MODE = False

# Video output
OUTPUT_CODEC = "mp4v"


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class Config:
    model_path: str = MODEL_PATH

    use_sahi: bool = USE_SAHI
    conf_threshold: float = CONF_THRESHOLD
    slice_size: int = SAHI_SLICE_SIZE
    slice_overlap: float = SAHI_OVERLAP

    max_track_age: int = MAX_TRACK_AGE
    max_track_distance: float = MAX_TRACK_DISTANCE
    min_track_length: int = MIN_TRACK_LENGTH

    detect_every_n: int = DETECT_EVERY_N_FRAMES

    sync_enabled: bool = SYNC_ENABLED
    sync_spatial_radius: float = SYNC_SPATIAL_RADIUS
    sync_temporal_window: int = SYNC_TEMPORAL_WINDOW
    min_sync_group_size: int = MIN_SYNC_GROUP_SIZE

    trail_fade: float = TRAIL_FADE
    constellation_fade: float = CONSTELLATION_FADE
    constellation_max_dist: float = CONSTELLATION_MAX_DISTANCE

    save_pattern_images: bool = SAVE_PATTERN_IMAGES
    max_pattern_images: int = MAX_PATTERN_IMAGES
    pattern_min_interval_frames: int = PATTERN_MIN_INTERVAL_FRAMES

    clean_mode: bool = CLEAN_MODE


@dataclass
class Track:
    track_id: int
    positions: Deque[np.ndarray] = field(
        default_factory=lambda: deque(maxlen=100)
    )
    ages: Deque[int] = field(default_factory=lambda: deque(maxlen=100))
    last_seen: int = 0
    missed_frames: int = 0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    is_active: bool = True
    confidence: float = 0.0

    @property
    def current_pos(self) -> Tuple[float, float]:
        if not self.positions:
            return 0.0, 0.0
        p = self.positions[-1]
        return float(p[0]), float(p[1])

    @property
    def trail(self) -> List[Tuple[int, int]]:
        return [
            (int(p[0]), int(p[1]))
            for p in self.positions
        ]


@dataclass
class PatternEvent:
    pattern_id: int
    frame: int
    timestamp_seconds: float
    group_size: int
    track_ids: List[int]
    center_x: float
    center_y: float
    member_positions: List[Tuple[int, int]]
    image_path: str = ""


# ============================================================
# TRACKER
# ============================================================

class FireflyTracker:
    """Simple centroid/velocity tracker designed for small firefly detections."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tracks: List[Track] = []
        self.next_id = 0

    def update(
        self,
        detections: List[Tuple[float, float, float]],
        frame_idx: int,
    ) -> List[Track]:

        # Predict forward using the current velocity.
        for track in self.tracks:
            if track.positions:
                predicted = track.current_pos + track.velocity
                track.positions.append(np.array(predicted, dtype=np.float32))
                previous_age = track.ages[-1] if track.ages else 0
                track.ages.append(previous_age + 1)

        used_detections = set()

        active_tracks = [
            t for t in self.tracks
            if t.missed_frames < self.cfg.max_track_age
        ]
        active_tracks.sort(key=lambda t: t.last_seen, reverse=True)

        # Greedy nearest-neighbour association.
        for track in active_tracks:
            tx, ty = track.current_pos
            best_idx: Optional[int] = None
            best_distance = self.cfg.max_track_distance

            for i, (dx, dy, _conf) in enumerate(detections):
                if i in used_detections:
                    continue

                distance = math.hypot(dx - tx, dy - ty)

                if distance < best_distance:
                    best_distance = distance
                    best_idx = i

            if best_idx is not None:
                dx, dy, conf = detections[best_idx]

                if len(track.positions) > 1:
                    old = np.array(track.positions[-2], dtype=np.float32)
                    new = np.array([dx, dy], dtype=np.float32)
                    measured_velocity = new - old
                    track.velocity = (
                        0.7 * track.velocity
                        + 0.3 * measured_velocity
                    )

                # Replace prediction with actual detection.
                if track.positions:
                    track.positions.pop()
                if track.ages:
                    track.ages.pop()

                track.positions.append(
                    np.array([dx, dy], dtype=np.float32)
                )
                track.ages.append(0)

                track.last_seen = frame_idx
                track.missed_frames = 0
                track.is_active = True
                track.confidence = float(conf)

                used_detections.add(best_idx)

            else:
                track.missed_frames += 1
                track.is_active = False

        # Create new tracks for unmatched detections.
        for i, (dx, dy, conf) in enumerate(detections):
            if i in used_detections:
                continue

            track = Track(
                track_id=self.next_id,
                last_seen=frame_idx,
                confidence=float(conf),
            )
            track.positions.append(
                np.array([dx, dy], dtype=np.float32)
            )
            track.ages.append(0)

            self.tracks.append(track)
            self.next_id += 1

        # Remove tracks that have been missing for too long.
        self.tracks = [
            t for t in self.tracks
            if t.missed_frames < self.cfg.max_track_age
        ]

        # Return visible/recent tracks.
        return [
            t for t in self.tracks
            if t.is_active or t.missed_frames < 3
        ]


# ============================================================
# SYNCHRONY ANALYSIS
# ============================================================

class SyncDetector:
    """
    Detects spatially close tracks that have recent temporal
    co-occurrence.

    Important:
    The current project measures temporal co-occurrence of active
    detections/tracks. It does not independently measure physical
    brightness on/off flash events.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.history: Dict[int, Deque[int]] = {}
        self.constellation_lines: Deque[
            Tuple[Tuple[int, int], Tuple[int, int], float]
        ] = deque(maxlen=1000)

        self.current_groups: List[set] = []
        self.total_sync_events = 0

    def update(
        self,
        tracks: List[Track],
        frame_idx: int,
    ) -> List[set]:

        if not self.cfg.sync_enabled:
            self.current_groups = []
            return []

        active_tracks = [t for t in tracks if t.is_active]

        active_positions: Dict[int, Tuple[float, float]] = {}

        for track in active_tracks:
            self.history.setdefault(
                track.track_id,
                deque(maxlen=20),
            )
            self.history[track.track_id].append(frame_idx)

            active_positions[track.track_id] = track.current_pos

        track_ids = list(active_positions.keys())
        groups: List[set] = []
        checked = set()

        for i, tid1 in enumerate(track_ids):
            if tid1 in checked:
                continue

            group = {tid1}
            x1, y1 = active_positions[tid1]

            for tid2 in track_ids[i + 1:]:
                if tid2 in checked:
                    continue

                x2, y2 = active_positions[tid2]

                spatial_distance = math.hypot(
                    x1 - x2,
                    y1 - y2,
                )

                if spatial_distance > self.cfg.sync_spatial_radius:
                    continue

                hist1 = list(self.history.get(tid1, []))
                hist2 = list(self.history.get(tid2, []))

                synchronized = any(
                    abs(a - b) <= self.cfg.sync_temporal_window
                    for a in hist1[-3:]
                    for b in hist2[-3:]
                )

                if synchronized:
                    group.add(tid2)

            if len(group) >= self.cfg.min_sync_group_size:
                groups.append(group)
                checked.update(group)

        # Create constellation edges for newly observed groups.
        for group in groups:
            ids = list(group)

            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    p1 = tuple(
                        int(v)
                        for v in active_positions[ids[i]]
                    )
                    p2 = tuple(
                        int(v)
                        for v in active_positions[ids[j]]
                    )

                    if math.hypot(
                        p1[0] - p2[0],
                        p1[1] - p2[1],
                    ) <= self.cfg.constellation_max_dist:

                        self.constellation_lines.append(
                            (p1, p2, 1.0)
                        )

        if groups:
            self.total_sync_events += len(groups)

        # Fade old constellation lines.
        faded_lines = deque(maxlen=1000)

        for p1, p2, alpha in self.constellation_lines:
            new_alpha = alpha * self.cfg.constellation_fade

            if new_alpha > 0.03:
                faded_lines.append(
                    (p1, p2, new_alpha)
                )

        self.constellation_lines = faded_lines
        self.current_groups = groups

        return groups


# ============================================================
# VISUALIZER
# ============================================================

class CinematicVisualizer:
    """
    Cinematic visualization:
      - soft firefly glow
      - short fading trails
      - subtle constellation connections
      - synchronization pulse
      - minimal HUD
    """

    def __init__(
        self,
        cfg: Config,
        width: int,
        height: int,
    ):
        self.cfg = cfg
        self.width = width
        self.height = height

        self.trail_layer = np.zeros(
            (height, width, 3),
            dtype=np.float32,
        )

        self.constellation_layer = np.zeros(
            (height, width, 3),
            dtype=np.float32,
        )

        self.last_sync_groups: List[set] = []

    @staticmethod
    def _add_glow(
        layer: np.ndarray,
        x: int,
        y: int,
        strength: float,
    ) -> None:
        """Draw a soft multi-layer glow around a firefly."""

        h, w = layer.shape[:2]

        if x < 0 or x >= w or y < 0 or y >= h:
            return

        # OpenCV uses BGR.
        core = (255.0, 235.0, 120.0)
        halo = (180.0, 190.0, 70.0)

        # Large faint halo.
        cv2.circle(
            layer,
            (x, y),
            GLOW_RADIUS_LARGE,
            tuple(c * 0.035 * strength for c in halo),
            -1,
            cv2.LINE_AA,
        )

        # Medium halo.
        cv2.circle(
            layer,
            (x, y),
            GLOW_RADIUS_SMALL,
            tuple(c * 0.09 * strength for c in halo),
            -1,
            cv2.LINE_AA,
        )

        # Bright core.
        cv2.circle(
            layer,
            (x, y),
            CORE_RADIUS,
            tuple(c * strength for c in core),
            -1,
            cv2.LINE_AA,
        )

    def _draw_soft_trail(self, track: Track) -> None:
        points = track.trail

        if len(points) < 2:
            return

        # Keep only recent points so the forest doesn't become saturated.
        points = points[-18:]

        for i in range(1, len(points)):
            p1 = points[i - 1]
            p2 = points[i]

            age_factor = i / max(1, len(points) - 1)

            if track.is_active:
                alpha = 0.035 + 0.11 * age_factor
            else:
                alpha = 0.015 + 0.05 * age_factor

            color = (
                80.0 * alpha,
                150.0 * alpha,
                255.0 * alpha,
            )

            cv2.line(
                self.trail_layer,
                p1,
                p2,
                color,
                1,
                cv2.LINE_AA,
            )

    def render(
        self,
        frame: np.ndarray,
        tracks: List[Track],
        sync: SyncDetector,
        frame_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray]:

        # Fade persistent layers.
        self.trail_layer *= self.cfg.trail_fade
        self.constellation_layer *= self.cfg.constellation_fade

        # --------------------------------------------------------
        # 1. Trails
        # --------------------------------------------------------
        for track in tracks:
            if len(track.trail) >= 2:
                self._draw_soft_trail(track)

        # --------------------------------------------------------
        # 2. Constellation
        # --------------------------------------------------------
        for p1, p2, alpha in sync.constellation_lines:
            # Warm gold.
            color = (
                120.0 * alpha,
                185.0 * alpha,
                255.0 * alpha,
            )

            cv2.line(
                self.constellation_layer,
                p1,
                p2,
                color,
                1,
                cv2.LINE_AA,
            )

        # --------------------------------------------------------
        # 3. Firefly glow layer
        # --------------------------------------------------------
        glow_layer = np.zeros_like(self.trail_layer)

        for track in tracks:
            if not track.is_active:
                continue

            x, y = track.current_pos

            # Confidence affects brightness.
            strength = float(
                np.clip(
                    0.45 + track.confidence * 0.8,
                    0.45,
                    1.35,
                )
            )

            self._add_glow(
                glow_layer,
                int(x),
                int(y),
                strength,
            )

        # --------------------------------------------------------
        # 4. Synchronization pulse
        # --------------------------------------------------------
        pulse_layer = np.zeros_like(self.trail_layer)

        for group in sync.current_groups:
            # Find group members.
            members = [
                t for t in tracks
                if t.is_active and t.track_id in group
            ]

            if len(members) < 2:
                continue

            # Draw a short bright connection pulse.
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    x1, y1 = members[i].current_pos
                    x2, y2 = members[j].current_pos

                    distance = math.hypot(x1 - x2, y1 - y2)

                    if distance > self.cfg.constellation_max_dist:
                        continue

                    cv2.line(
                        pulse_layer,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (170.0, 215.0, 255.0),
                        2,
                        cv2.LINE_AA,
                    )

        # --------------------------------------------------------
        # 5. Composite
        # --------------------------------------------------------
        frame_f = frame.astype(np.float32)

        frame_f += self.trail_layer
        frame_f += self.constellation_layer * 0.75
        frame_f += glow_layer
        frame_f += pulse_layer * 0.45

        frame_f = np.clip(frame_f, 0, 255)

        output = frame_f.astype(np.uint8)

        # --------------------------------------------------------
        # 6. Minimal HUD
        # --------------------------------------------------------
        if not self.cfg.clean_mode:
            active_count = sum(
                1 for t in tracks
                if t.is_active
            )

            tracked_count = len(tracks)
            sync_count = len(sync.current_groups)

            hud = [
                f"FIREFLY SYNCHRONY  |  {active_count} ACTIVE",
                f"TRACKED {tracked_count}  |  SYNCHRONIZED GROUPS {sync_count}",
            ]

            y = 28

            for index, text in enumerate(hud):
                # Very subtle translucent dark background.
                (tw, th), _ = cv2.getTextSize(
                    text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    1,
                )

                overlay = output.copy()
                cv2.rectangle(
                    overlay,
                    (10, y - 17),
                    (22 + tw, y + 7),
                    (0, 0, 0),
                    -1,
                )

                output = cv2.addWeighted(
                    overlay,
                    0.38,
                    output,
                    0.62,
                    0,
                )

                cv2.putText(
                    output,
                    text,
                    (16, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (225, 235, 240),
                    1,
                    cv2.LINE_AA,
                )

                y += 25

        # --------------------------------------------------------
        # 7. Pattern-only image for dashboard
        # --------------------------------------------------------
        pattern_image = self.create_pattern_image(
            tracks,
            sync,
        )

        return output, pattern_image

    def create_pattern_image(
        self,
        tracks: List[Track],
        sync: SyncDetector,
    ) -> np.ndarray:
        """
        Create a standalone dark constellation image.

        This is intentionally independent of the original video frame.
        The future Streamlit app can display these PNGs as individual
        "patterns" / "constellations".
        """

        canvas = np.zeros(
            (self.height, self.width, 3),
            dtype=np.uint8,
        )

        # Very dark neutral background.
        canvas[:] = (5, 8, 10)

        # Draw old constellation lines.
        for p1, p2, alpha in sync.constellation_lines:
            intensity = int(
                np.clip(150 * alpha, 0, 255)
            )

            cv2.line(
                canvas,
                p1,
                p2,
                (intensity, int(intensity * 0.82), 30),
                1,
                cv2.LINE_AA,
            )

        # Draw active nodes with glow.
        glow = np.zeros_like(canvas, dtype=np.float32)

        for track in tracks:
            if not track.is_active:
                continue

            x, y = track.current_pos
            self._add_glow(
                glow,
                int(x),
                int(y),
                1.0,
            )

        canvas_f = canvas.astype(np.float32) + glow
        canvas_f = np.clip(canvas_f, 0, 255)

        return canvas_f.astype(np.uint8)


# ============================================================
# DETECTOR
# ============================================================

class FireflyDetector:
    def __init__(self, cfg: Config):
        self.cfg = cfg

        if HAS_TORCH and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        print(f"Device: {self.device}")

        self.use_sahi = (
            cfg.use_sahi
            and SAHI_AVAILABLE
        )

        if cfg.use_sahi and not SAHI_AVAILABLE:
            print(
                "SAHI requested but not installed. "
                "Falling back to standard YOLO."
            )

        if self.use_sahi:
            print("Detection mode: YOLO + SAHI")
            print(
                f"SAHI: {cfg.slice_size}x{cfg.slice_size}, "
                f"overlap={cfg.slice_overlap}"
            )

            self.model = AutoDetectionModel.from_pretrained(
                model_type="yolov8",
                model_path=cfg.model_path,
                confidence_threshold=cfg.conf_threshold,
                device=self.device,
            )

        else:
            print("Detection mode: Standard YOLO")

            self.model = YOLO(cfg.model_path)
            self.model.to(self.device)

    def predict(
        self,
        frame: np.ndarray,
    ) -> List[Tuple[float, float, float]]:

        detections = []

        if self.use_sahi:
            result = get_sliced_prediction(
                frame,
                self.model,
                slice_height=self.cfg.slice_size,
                slice_width=self.cfg.slice_size,
                overlap_height_ratio=self.cfg.slice_overlap,
                overlap_width_ratio=self.cfg.slice_overlap,
                postprocess_type="NMS",
                postprocess_match_metric="IOS",
                verbose=0,
            )

            for obj in result.object_prediction_list:
                bbox = obj.bbox

                x = (bbox.minx + bbox.maxx) / 2
                y = (bbox.miny + bbox.maxy) / 2

                detections.append(
                    (
                        float(x),
                        float(y),
                        float(obj.score.value),
                    )
                )

        else:
            results = self.model(
                frame,
                conf=self.cfg.conf_threshold,
                verbose=False,
            )

            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    x, y, _, _ = (
                        box.xywh[0]
                        .cpu()
                        .numpy()
                    )

                    confidence = float(
                        box.conf[0]
                        .cpu()
                        .numpy()
                    )

                    detections.append(
                        (
                            float(x),
                            float(y),
                            confidence,
                        )
                    )

        return detections


# ============================================================
# PATTERN EXPORT
# ============================================================

class PatternExporter:
    """
    Saves standalone pattern images and machine-readable metadata
    for the future Streamlit dashboard.
    """

    def __init__(
        self,
        cfg: Config,
        pattern_dir: Path,
        metadata_path: Path,
        fps: float,
    ):
        self.cfg = cfg
        self.pattern_dir = pattern_dir
        self.metadata_path = metadata_path
        self.fps = fps

        self.events: List[PatternEvent] = []
        self.last_saved_frame = -10**9

        self.pattern_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def should_save(
        self,
        frame_idx: int,
        groups: List[set],
    ) -> bool:

        if not self.cfg.save_pattern_images:
            return False

        if len(self.events) >= self.cfg.max_pattern_images:
            return False

        if not groups:
            return False

        if (
            frame_idx - self.last_saved_frame
            < self.cfg.pattern_min_interval_frames
        ):
            return False

        return True

    def save(
        self,
        frame_idx: int,
        groups: List[set],
        tracks: List[Track],
        pattern_image: np.ndarray,
    ) -> Optional[PatternEvent]:

        if not self.should_save(frame_idx, groups):
            return None

        # Use the largest synchronization group as the main pattern.
        group = max(groups, key=len)

        track_lookup = {
            t.track_id: t
            for t in tracks
        }

        positions = []

        for tid in group:
            track = track_lookup.get(tid)

            if track is not None:
                x, y = track.current_pos
                positions.append(
                    (int(x), int(y))
                )

        if len(positions) < 2:
            return None

        center_x = float(
            np.mean([p[0] for p in positions])
        )
        center_y = float(
            np.mean([p[1] for p in positions])
        )

        pattern_id = len(self.events) + 1

        filename = (
            f"pattern_{pattern_id:03d}_"
            f"frame_{frame_idx:06d}.png"
        )

        output_path = self.pattern_dir / filename

        # Resize only for the dashboard image; keep the original
        # coordinate system for metadata.
        pattern_for_save = cv2.resize(
            pattern_image,
            (PATTERN_WIDTH, PATTERN_HEIGHT),
            interpolation=cv2.INTER_AREA,
        )

        cv2.imwrite(
            str(output_path),
            pattern_for_save,
        )

        event = PatternEvent(
            pattern_id=pattern_id,
            frame=frame_idx,
            timestamp_seconds=(
                frame_idx / self.fps
                if self.fps > 0
                else 0.0
            ),
            group_size=len(group),
            track_ids=sorted(
                int(tid)
                for tid in group
            ),
            center_x=center_x,
            center_y=center_y,
            member_positions=positions,
            image_path=str(
                output_path.as_posix()
            ),
        )

        self.events.append(event)
        self.last_saved_frame = frame_idx

        return event

    def write_metadata(self) -> None:
        data = {
            "project": "Firefly Synchrony Mapper",
            "description": (
                "Detected firefly temporal co-occurrence "
                "patterns exported for visualization."
            ),
            "pattern_count": len(self.events),
            "patterns": [
                {
                    "pattern_id": event.pattern_id,
                    "frame": event.frame,
                    "timestamp_seconds": round(
                        event.timestamp_seconds,
                        3,
                    ),
                    "group_size": event.group_size,
                    "track_ids": event.track_ids,
                    "center": {
                        "x": round(
                            event.center_x,
                            2,
                        ),
                        "y": round(
                            event.center_y,
                            2,
                        ),
                    },
                    "member_positions": [
                        {
                            "x": p[0],
                            "y": p[1],
                        }
                        for p in event.member_positions
                    ],
                    "image": event.image_path,
                }
                for event in self.events
            ],
        }

        self.metadata_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.metadata_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                indent=2,
            )


# ============================================================
# MAIN VIDEO PROCESSING
# ============================================================

def process_video(
    input_path: str,
    output_path: Path,
    cfg: Config,
) -> None:

    input_path_obj = Path(input_path)

    if not input_path_obj.exists():
        raise FileNotFoundError(
            f"Input video not found: {input_path}"
        )

    model_path_obj = Path(cfg.model_path)

    if not model_path_obj.exists():
        raise FileNotFoundError(
            f"Model not found: {cfg.model_path}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if cfg.save_pattern_images:
        PATTERN_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

    cap = cv2.VideoCapture(
        str(input_path_obj)
    )

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {input_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 30.0

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )
    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    duration = (
        total_frames / fps
        if fps > 0
        else 0
    )

    print()
    print("=" * 62)
    print("FIREFLY SYNCHRONY MAPPER")
    print("=" * 62)
    print(f"Input:       {input_path}")
    print(f"Resolution:  {width}x{height}")
    print(f"FPS:         {fps:.2f}")
    print(f"Frames:      {total_frames}")
    print(f"Duration:    {duration:.2f}s")
    print(f"Model:       {cfg.model_path}")
    print(f"Confidence:  {cfg.conf_threshold}")
    print(f"SAHI:        {cfg.use_sahi}")
    print(f"Output:      {output_path}")
    print(f"Patterns:    {PATTERN_DIR}")
    print("=" * 62)
    print()

    detector = FireflyDetector(cfg)
    tracker = FireflyTracker(cfg)
    sync_detector = SyncDetector(cfg)

    visualizer = CinematicVisualizer(
        cfg,
        width,
        height,
    )

    pattern_exporter = PatternExporter(
        cfg,
        PATTERN_DIR,
        PATTERN_METADATA,
        fps,
    )

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(
            *OUTPUT_CODEC
        ),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not initialize video writer."
        )

    frame_idx = 0
    last_detections: List[
        Tuple[float, float, float]
    ] = []

    progress = tqdm(
        total=total_frames if total_frames > 0 else None,
        desc="Mapping",
    )

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            # ----------------------------------------------------
            # Detection
            # ----------------------------------------------------
            if (
                frame_idx
                % cfg.detect_every_n
                == 0
            ):
                last_detections = detector.predict(
                    frame
                )

            # ----------------------------------------------------
            # Tracking
            # ----------------------------------------------------
            tracks = tracker.update(
                last_detections,
                frame_idx,
            )

            # ----------------------------------------------------
            # Synchrony
            # ----------------------------------------------------
            sync_groups = sync_detector.update(
                tracks,
                frame_idx,
            )

            # ----------------------------------------------------
            # Visualization
            # ----------------------------------------------------
            output_frame, pattern_image = (
                visualizer.render(
                    frame,
                    tracks,
                    sync_detector,
                    frame_idx,
                )
            )

            writer.write(output_frame)

            # ----------------------------------------------------
            # Pattern snapshots
            # ----------------------------------------------------
            event = pattern_exporter.save(
                frame_idx,
                sync_groups,
                tracks,
                pattern_image,
            )

            if event is not None:
                tqdm.write(
                    f"Pattern {event.pattern_id:03d} | "
                    f"time={event.timestamp_seconds:.2f}s | "
                    f"group={event.group_size}"
                )

            # ----------------------------------------------------
            # Optional local preview
            # ----------------------------------------------------
            if not cfg.clean_mode and frame_idx % 30 == 0:
                preview_width = max(
                    1,
                    width // 3,
                )
                preview_height = max(
                    1,
                    height // 3,
                )

                preview = cv2.resize(
                    output_frame,
                    (
                        preview_width,
                        preview_height,
                    ),
                )

                cv2.imshow(
                    "Firefly Synchrony Mapper",
                    preview,
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    print(
                        "\nProcessing stopped by user."
                    )
                    break

            frame_idx += 1
            progress.update(1)

    finally:
        progress.close()

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        pattern_exporter.write_metadata()

    print()
    print("=" * 62)
    print("PROCESSING COMPLETE")
    print("=" * 62)
    print(f"Processed video: {output_path}")
    print(
        f"Unique tracked IDs: {tracker.next_id}"
    )
    print(
        f"Synchronization events: "
        f"{sync_detector.total_sync_events}"
    )
    print(
        f"Pattern images: "
        f"{len(pattern_exporter.events)}"
    )
    print(
        f"Pattern metadata: "
        f"{PATTERN_METADATA}"
    )
    print("=" * 62)


# ============================================================
# ENTRY POINT
# ============================================================

def main() -> None:
    cfg = Config()

    process_video(
        INPUT_VIDEO,
        PROCESSED_VIDEO,
        cfg,
    )


if __name__ == "__main__":
    main()
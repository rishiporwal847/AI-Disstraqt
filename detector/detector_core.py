"""
DissTraqt Combined Distraction Detector Engine
Integrates YOLO object tracking and MediaPipe 3D solvePnP face analysis.
Manages per-person distraction timers with grace periods and reports violations dynamically.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set, Any
import cv2
import numpy as np

import sys
from pathlib import Path

# Ensure project root directory is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DistractionConfig

try:
    from .face_mesh import MediaPipeFaceAnalyzer
    from .yolo_tracker import YOLOTrackerEngine
except ImportError:
    from face_mesh import MediaPipeFaceAnalyzer
    from yolo_tracker import YOLOTrackerEngine


@dataclass
class PersonAttentionState:
    track_id: int
    first_seen: float
    last_seen: float

    # Phone state
    phone_detected: bool = False
    phone_start: Optional[float] = None
    last_seen_with_phone: Optional[float] = None
    phone_duration: float = 0.0
    phone_violation_reported: bool = False

    # Gaze state
    gaze_horizontal_deg: float = 0.0
    gaze_vertical_deg: float = 0.0
    gaze_away_start: Optional[float] = None
    last_seen_gaze_away: Optional[float] = None
    gaze_away_duration: float = 0.0
    gaze_violation_reported: bool = False

    # Head pose state
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    head_roll: float = 0.0
    head_down_start: Optional[float] = None
    last_seen_head_away: Optional[float] = None
    head_down_duration: float = 0.0
    head_violation_reported: bool = False


class DistractionDetectorCore:
    def __init__(self, config: DistractionConfig):
        self.config = config
        self.yolo_engine = YOLOTrackerEngine(model_weights=config.MODEL_WEIGHTS)
        self.face_analyzer = MediaPipeFaceAnalyzer()
        self.person_states: Dict[int, PersonAttentionState] = {}
        # Maps raw YOLO track_id -> stable_id, and tracks last known box + timestamp
        self._raw_to_stable_id: Dict[int, int] = {}
        self._stable_last_box: Dict[int, Tuple[List[float], float]] = {}
        self._next_stable_id: int = 1
        self._draw_lock = __import__('threading').Lock()
        self._last_people: List[Tuple[int, List[float], float]] = []
        self._last_phones: List[Tuple[List[float], float]] = []
        self._last_draw_time: float = 0.0

    @staticmethod
    def _box_iou(b1: List[float], b2: List[float]) -> float:
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0:
            return 0.0
        a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return inter / (a1 + a2 - inter)

    def _stabilize_people_ids(
        self,
        raw_people: List[Tuple[int, List[float], float]],
        now: float
    ) -> List[Tuple[int, List[float], float]]:
        """Keep track IDs stable across brief occlusion / tracker ID churn."""
        # Which stable IDs are already claimed by known raw IDs in this frame
        claimed_stable = set()
        for raw_tid, _, _ in raw_people:
            if raw_tid in self._raw_to_stable_id:
                claimed_stable.add(self._raw_to_stable_id[raw_tid])

        stabilized: List[Tuple[int, List[float], float]] = []
        for raw_tid, box, conf in raw_people:
            if raw_tid in self._raw_to_stable_id:
                sid = self._raw_to_stable_id[raw_tid]
            else:
                # Check if this new raw_tid matches a recently seen unclaimed stable_id
                best_sid = None
                best_score = 0.0
                for cand_sid, (cand_box, last_t) in self._stable_last_box.items():
                    if cand_sid in claimed_stable:
                        continue
                    if (now - last_t) > 30.0:
                        continue
                    iou = self._box_iou(box, cand_box)
                    if iou >= 0.25 and iou > best_score:
                        best_score = iou
                        best_sid = cand_sid

                if best_sid is not None:
                    sid = best_sid
                else:
                    sid = self._next_stable_id
                    self._next_stable_id += 1

                self._raw_to_stable_id[raw_tid] = sid
                claimed_stable.add(sid)

            self._stable_last_box[sid] = (box, now)
            stabilized.append((sid, box, conf))

        return stabilized

    def update_config(self, new_config: DistractionConfig):
        """Update live detection thresholds dynamically."""
        self.config = new_config

    def process_frame(
        self,
        frame: np.ndarray,
        yolo_result
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], Dict[int, PersonAttentionState]]:
        """
        Process a single frame result.
        Returns:
            annotated_frame: Frame with bounding boxes & status drawn
            new_violations: List of newly triggered violation dicts
            person_states: Current map of person states
        """
        now = time.time()
        frame_h, frame_w = frame.shape[:2]

        # 1. Extract YOLO detections & stabilize track IDs
        raw_people, phones = self.yolo_engine.extract_detections(yolo_result)
        people = self._stabilize_people_ids(raw_people, now)
        people_with_phone = self.yolo_engine.match_phones_to_people(people, phones)

        # 2. Extract MediaPipe Face Landmarks + 3D Pose / Gaze
        face_analysis = self.face_analyzer.analyze_frame_faces(frame, people)

        new_violations: List[Dict[str, Any]] = []

        # 3. Update state for each tracked person
        for tid, box, conf in people:
            if tid not in self.person_states:
                self.person_states[tid] = PersonAttentionState(
                    track_id=tid,
                    first_seen=now,
                    last_seen=now
                )

            state = self.person_states[tid]
            state.last_seen = now

            # --- A. PHONE INTERACTION ---
            has_phone = tid in people_with_phone
            state.phone_detected = has_phone

            if has_phone:
                if state.phone_start is None:
                    state.phone_start = now
                    state.phone_violation_reported = False
                state.last_seen_with_phone = now
            elif state.last_seen_with_phone is not None and (now - state.last_seen_with_phone) > self.config.GRACE_PERIOD_SEC:
                state.phone_start = None
                state.last_seen_with_phone = None

            state.phone_duration = (now - state.phone_start) if state.phone_start is not None else 0.0

            if state.phone_duration >= self.config.PHONE_THRESHOLD_SEC and not state.phone_violation_reported:
                new_violations.append({
                    'person_id': tid,
                    'event_type': 'phone',
                    'duration': state.phone_duration,
                    'timestamp': now
                })
                state.phone_violation_reported = True

            # --- B. GAZE & HEAD POSE ---
            if tid in face_analysis:
                fa = face_analysis[tid]
                state.head_pitch = fa['pitch']
                state.head_yaw = fa['yaw']
                state.head_roll = fa['roll']
                state.gaze_horizontal_deg = fa['gaze_h_deg']
                state.gaze_vertical_deg = fa['gaze_v_deg']

                # Gaze away condition
                gaze_away_now = abs(fa['gaze_h_deg']) > self.config.GAZE_AWAY_THRESHOLD_DEG or abs(fa['gaze_v_deg']) > self.config.GAZE_AWAY_THRESHOLD_DEG
                # Head away / down condition
                head_down_now = fa['pitch'] > self.config.HEAD_DOWN_THRESHOLD_DEG or abs(fa['yaw']) > self.config.HEAD_YAW_THRESHOLD_DEG

                # Update Gaze Timer
                if gaze_away_now:
                    if state.gaze_away_start is None:
                        state.gaze_away_start = now
                        state.gaze_violation_reported = False
                    state.last_seen_gaze_away = now
                elif state.last_seen_gaze_away is not None and (now - state.last_seen_gaze_away) > self.config.GRACE_PERIOD_SEC:
                    state.gaze_away_start = None
                    state.last_seen_gaze_away = None

                # Update Head Down Timer
                if head_down_now:
                    if state.head_down_start is None:
                        state.head_down_start = now
                        state.head_violation_reported = False
                    state.last_seen_head_away = now
                elif state.last_seen_head_away is not None and (now - state.last_seen_head_away) > self.config.GRACE_PERIOD_SEC:
                    state.head_down_start = None
                    state.last_seen_head_away = None
            else:
                # Decay timers if face not detected this frame
                if state.last_seen_gaze_away is not None and (now - state.last_seen_gaze_away) > self.config.GRACE_PERIOD_SEC:
                    state.gaze_away_start = None
                    state.last_seen_gaze_away = None

                if state.last_seen_head_away is not None and (now - state.last_seen_head_away) > self.config.GRACE_PERIOD_SEC:
                    state.head_down_start = None
                    state.last_seen_head_away = None

            state.gaze_away_duration = (now - state.gaze_away_start) if state.gaze_away_start is not None else 0.0
            state.head_down_duration = (now - state.head_down_start) if state.head_down_start is not None else 0.0

            # Trigger gaze violation
            if state.gaze_away_duration >= self.config.GAZE_AWAY_THRESHOLD_SEC and not state.gaze_violation_reported:
                new_violations.append({
                    'person_id': tid,
                    'event_type': 'gaze_away',
                    'duration': state.gaze_away_duration,
                    'timestamp': now
                })
                state.gaze_violation_reported = True

            # Trigger head down violation
            if state.head_down_duration >= self.config.HEAD_DOWN_THRESHOLD_SEC and not state.head_violation_reported:
                new_violations.append({
                    'person_id': tid,
                    'event_type': 'head_down',
                    'duration': state.head_down_duration,
                    'timestamp': now
                })
                state.head_violation_reported = True

        # Cache latest detections for 30 FPS overlay rendering
        with self._draw_lock:
            self._last_people = list(people)
            self._last_phones = list(phones)
            self._last_draw_time = now

        # 4. Draw Annotations on Frame
        annotated_frame = self.draw_latest_annotations(frame)
        return annotated_frame, new_violations, self.person_states

    def draw_latest_annotations(self, frame: np.ndarray) -> np.ndarray:
        """Draw the latest tracked bounding boxes and violation labels onto any frame (thread-safe, 30 FPS)."""
        annotated_frame = frame.copy()
        frame_h, frame_w = frame.shape[:2]

        with self._draw_lock:
            # Clear stale boxes if no inference update in > 1.5s
            if (time.time() - self._last_draw_time) > 1.5:
                return annotated_frame
            people = list(self._last_people)
            phones = list(self._last_phones)

        for tid, box, conf in people:
            if tid not in self.person_states:
                continue

            state = self.person_states[tid]
            x1, y1, x2, y2 = map(int, box)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(frame_w - 1, x2)
            y2 = min(frame_h - 1, y2)

            active_violations = []
            if state.phone_duration >= self.config.PHONE_THRESHOLD_SEC:
                active_violations.append((f"PHONE USE ({state.phone_duration:.1f}s)", (0, 0, 255)))
            if state.gaze_away_duration >= self.config.GAZE_AWAY_THRESHOLD_SEC:
                active_violations.append((f"GAZE AWAY ({state.gaze_away_duration:.1f}s)", (0, 140, 255)))
            if state.head_down_duration >= self.config.HEAD_DOWN_THRESHOLD_SEC:
                active_violations.append((f"HEAD DOWN ({state.head_down_duration:.1f}s)", (255, 180, 0)))

            if active_violations:
                color = active_violations[0][1]
                violation_names = " + ".join(v[0] for v in active_violations)
                label = f"ID {tid} | VIOLATION: {violation_names}"
                thickness = 3
            else:
                color = (138, 234, 74)  # Neon mint BGR
                label = f"ID {tid} | ATTENTIVE"
                thickness = 2

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)

            corner_len = max(10, min(22, (x2 - x1) // 5, (y2 - y1) // 5))
            for cx, cy, dx, dy in [
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ]:
                cv2.line(annotated_frame, (cx, cy), (cx + dx * corner_len, cy), color, thickness + 1)
                cv2.line(annotated_frame, (cx, cy), (cx, cy + dy * corner_len), color, thickness + 1)

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            font_thick = 2
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thick)
            pad_x, pad_y = 6, 5
            banner_h = th + pad_y * 2

            if y1 - banner_h >= 0:
                by1, by2 = y1 - banner_h, y1
            else:
                by1, by2 = y1, min(frame_h - 1, y1 + banner_h)

            bx1 = x1
            bx2 = min(frame_w - 1, x1 + tw + pad_x * 2)
            cv2.rectangle(annotated_frame, (bx1, by1), (bx2, by2), color, -1)

            text_color = (255, 255, 255) if active_violations else (15, 35, 30)
            cv2.putText(
                annotated_frame,
                label,
                (bx1 + pad_x, by2 - pad_y - 1),
                font,
                font_scale,
                text_color,
                font_thick,
                cv2.LINE_AA,
            )

        for box, conf in phones:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 140, 0), 2)
            cv2.putText(annotated_frame, f"phone {conf:.2f}", (x1, max(0, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 140, 0), 2)

        return annotated_frame

    def close(self):
        self.face_analyzer.close()


if __name__ == '__main__':
    print("=" * 60)
    print("DissTraqt Detector Core Self-Test")
    print("=" * 60)
    cfg = DistractionConfig()
    core = DistractionDetectorCore(cfg)
    print("✓ DistractionDetectorCore initialized successfully!")
    print(f"✓ Configuration: Phone {cfg.PHONE_THRESHOLD_SEC}s, Gaze {cfg.GAZE_AWAY_THRESHOLD_SEC}s, Head {cfg.HEAD_DOWN_THRESHOLD_SEC}s")
    core.close()
    print("=" * 60)

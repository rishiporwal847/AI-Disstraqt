"""
YOLO Person & Phone Tracker Engine
Uses ONNX Runtime DirectML (RTX 3050 GPU) when available for ~11ms/frame inference,
with automatic fallback to Ultralytics YOLO + ByteTrack on CPU.
Associates detected phones to tracked persons via spatial proximity.
"""

from pathlib import Path
from typing import List, Tuple, Set, Dict, Any, Optional
import cv2
import numpy as np


PERSON_CLASS = 0
PHONE_CLASS = 67


def _best_device() -> str:
    """Return 'dml:0' if DirectML GPU is available, 'cuda:0' if torch CUDA, else 'cpu'."""
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        if 'DmlExecutionProvider' in providers:
            print("🎮 GPU detected: DirectML (RTX 3050) — using DmlExecutionProvider")
            return 'dml:0'
        if 'CUDAExecutionProvider' in providers:
            print("🎮 GPU detected: CUDAExecutionProvider")
            return 'cuda:0'
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory // (1024**2)
            print(f"🎮 GPU detected: {name} ({vram} MB VRAM) — using CUDA")
            return 'cuda:0'
    except Exception:
        pass
    print("⚠️  No GPU acceleration found — running on CPU")
    return 'cpu'


DEVICE = _best_device()


def box_center(box: List[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def phone_near_person(person_box: List[float], phone_box: List[float], expand_ratio: float = 0.20) -> bool:
    """Check if phone center falls within expanded person bounding box."""
    px1, py1, px2, py2 = person_box
    w, h = px2 - px1, py2 - py1
    ex, ey = w * expand_ratio, h * expand_ratio
    ex1, ey1, ex2, ey2 = px1 - ex, py1 - ey, px2 + ex, py2 + ey
    cx, cy = box_center(phone_box)
    return ex1 <= cx <= ex2 and ey1 <= cy <= ey2


class _SimpleBoxes:
    """Minimal duck-typed replacement for ultralytics result.boxes."""
    def __init__(self, xyxys: List[List[float]], confs: List[float], clss: List[int], ids: Optional[List[int]]):
        self._xyxy = np.array(xyxys, dtype=np.float32) if xyxys else np.zeros((0, 4), dtype=np.float32)
        self._conf = np.array(confs, dtype=np.float32) if confs else np.zeros((0,), dtype=np.float32)
        self._cls = np.array(clss, dtype=np.int32) if clss else np.zeros((0,), dtype=np.int32)
        self._id = np.array(ids, dtype=np.int32) if ids is not None else None

    @property
    def xyxy(self):
        return self

    @property
    def conf(self):
        return self

    @property
    def cls(self):
        return self

    @property
    def id(self):
        return self._id_wrapper if self._id is not None else None

    def tolist(self):
        # Not called directly; extract_detections handles numpy/list via _TensorWrap
        return []


class _ArrayWrap:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def int(self):
        return _ArrayWrap(self._arr.astype(np.int32))

    def tolist(self):
        return self._arr.tolist()


class _OrtBoxes:
    def __init__(self, xyxys: np.ndarray, confs: np.ndarray, clss: np.ndarray, ids: Optional[np.ndarray]):
        self.xyxy = _ArrayWrap(xyxys)
        self.conf = _ArrayWrap(confs)
        self.cls = _ArrayWrap(clss)
        self.id = _ArrayWrap(ids) if ids is not None else None


class _OrtResult:
    def __init__(self, boxes: Optional[_OrtBoxes]):
        self.boxes = boxes


class _IoUTracker:
    """Fast persistent IoU tracker for person boxes (keeps IDs across brief occlusion)."""
    def __init__(self, max_age_frames: int = 180, iou_threshold: float = 0.25):
        self.max_age = max_age_frames
        self.iou_thresh = iou_threshold
        self._next_id = 1
        # tid -> (box [x1,y1,x2,y2], missed_frames)
        self._tracks: Dict[int, Tuple[List[float], int]] = {}

    def reset(self):
        self._tracks.clear()
        self._next_id = 1

    @staticmethod
    def _iou(b1: List[float], b2: List[float]) -> float:
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[2], b2[2])
        y2 = min(b1[3], b2[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        a1 = max(1e-6, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1e-6, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return inter / (a1 + a2 - inter)

    def update(self, person_boxes: List[List[float]]) -> List[int]:
        if not person_boxes:
            expired = [tid for tid, (_, age) in self._tracks.items() if age + 1 > self.max_age]
            for tid in list(self._tracks.keys()):
                box, age = self._tracks[tid]
                self._tracks[tid] = (box, age + 1)
            for tid in expired:
                del self._tracks[tid]
            return []

        assigned_tids: List[int] = [-1] * len(person_boxes)
        used_tracks: Set[int] = set()

        # Greedy IoU matching sorted by score
        pairs = []
        for bi, box in enumerate(person_boxes):
            for tid, (tbox, _) in self._tracks.items():
                iou = self._iou(box, tbox)
                if iou >= self.iou_thresh:
                    pairs.append((iou, bi, tid))
        pairs.sort(reverse=True)

        for _, bi, tid in pairs:
            if assigned_tids[bi] != -1 or tid in used_tracks:
                continue
            assigned_tids[bi] = tid
            used_tracks.add(tid)
            self._tracks[tid] = (person_boxes[bi], 0)

        # Age unmatched tracks
        for tid in list(self._tracks.keys()):
            if tid not in used_tracks:
                tbox, age = self._tracks[tid]
                if age + 1 > self.max_age:
                    del self._tracks[tid]
                else:
                    self._tracks[tid] = (tbox, age + 1)

        # Create new tracks for unmatched boxes
        for bi, tid in enumerate(assigned_tids):
            if tid == -1:
                new_tid = self._next_id
                self._next_id += 1
                assigned_tids[bi] = new_tid
                self._tracks[new_tid] = (person_boxes[bi], 0)

        return assigned_tids


class YOLOTrackerEngine:
    def __init__(self, model_weights: str = "yolov8n.pt"):
        self.model_weights = model_weights
        self.device = DEVICE
        self._ort_sess = None
        self._ort_input_name = None
        self._iou_tracker = _IoUTracker(max_age_frames=180, iou_threshold=0.25)
        self.model = None

        # Prefer ONNX Runtime DirectML GPU if yolov8n.onnx exists
        onnx_path = Path(model_weights).with_suffix('.onnx')
        if not onnx_path.exists():
            onnx_path = Path(__file__).resolve().parent.parent / "yolov8n.onnx"

        if onnx_path.exists() and self.device.startswith('dml'):
            try:
                import onnxruntime as ort
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._ort_sess = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=so,
                    providers=['DmlExecutionProvider', 'CPUExecutionProvider']
                )
                self._ort_input_name = self._ort_sess.get_inputs()[0].name
                # Warmup GPU
                dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
                self._ort_sess.run(None, {self._ort_input_name: dummy})
                print(f"✓ YOLO GPU (DirectML) ready using {onnx_path.name} — active: {self._ort_sess.get_providers()[0]}")
                return
            except Exception as e:
                print(f"⚠️  ORT DirectML init failed ({e}) — falling back to Ultralytics")
                self._ort_sess = None

        # Fallback: Ultralytics YOLO
        from ultralytics import YOLO
        self.model = YOLO(model_weights)
        if self.device == 'cuda:0':
            try:
                dummy = np.zeros((480, 640, 3), dtype=np.uint8)
                self.model.predict(source=dummy, device=self.device, verbose=False)
                print(f"✓ YOLO GPU warmup complete on {self.device}")
            except Exception as e:
                print(f"⚠️  GPU warmup failed: {e}")

    def reset_tracker(self):
        self._iou_tracker.reset()
        if self.model is not None:
            try:
                self.model.predictor = None
            except Exception:
                pass

    def _run_ort(self, frame: np.ndarray, conf: float) -> _OrtResult:
        h, w = frame.shape[:2]
        scale = min(640.0 / w, 640.0 / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        dw, dh = (640 - nw) // 2, (640 - nh) // 2

        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[dh:dh + nh, dw:dw + nw] = resized

        blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        blob = np.ascontiguousarray(blob[None])

        out = self._ort_sess.run(None, {self._ort_input_name: blob})[0][0]  # (84, 8400)
        preds = out.T  # (8400, 84)

        # Extract only target classes: 0 (person) and 67 (cell phone)
        p_scores = preds[:, 4 + PERSON_CLASS]
        ph_scores = preds[:, 4 + PHONE_CLASS]
        p_mask = p_scores >= conf
        ph_mask = ph_scores >= conf
        keep_mask = p_mask | ph_mask

        if not np.any(keep_mask):
            return _OrtResult(None)

        sub = preds[keep_mask]
        sub_p = p_scores[keep_mask]
        sub_ph = ph_scores[keep_mask]

        # Pick winning class between person (0) and phone (67)
        is_phone = sub_ph > sub_p
        scores = np.where(is_phone, sub_ph, sub_p)
        cls_ids = np.where(is_phone, PHONE_CLASS, PERSON_CLASS)

        cx, cy, bw, bh = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3]
        x1 = (cx - bw * 0.5 - dw) / scale
        y1 = (cy - bh * 0.5 - dh) / scale
        x2 = (cx + bw * 0.5 - dw) / scale
        y2 = (cy + bh * 0.5 - dh) / scale

        x1 = np.clip(x1, 0, w)
        y1 = np.clip(y1, 0, h)
        x2 = np.clip(x2, 0, w)
        y2 = np.clip(y2, 0, h)

        # NMS per class via class offset
        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        # Apply NMS separately for person and phone
        final_boxes: List[List[float]] = []
        final_confs: List[float] = []
        final_clss: List[int] = []
        person_boxes_for_track: List[List[float]] = []
        person_confs_for_track: List[float] = []

        for target_cls in (PERSON_CLASS, PHONE_CLASS):
            idxs = [i for i, c in enumerate(cls_ids) if c == target_cls]
            if not idxs:
                continue
            cls_boxes = [boxes_xywh[i] for i in idxs]
            cls_scores = [float(scores[i]) for i in idxs]
            kept = cv2.dnn.NMSBoxes(cls_boxes, cls_scores, conf, 0.45)
            if len(kept) == 0:
                continue
            for k in np.array(kept).flatten():
                orig_i = idxs[int(k)]
                b = [float(x1[orig_i]), float(y1[orig_i]), float(x2[orig_i]), float(y2[orig_i])]
                s = float(scores[orig_i])
                if target_cls == PERSON_CLASS:
                    person_boxes_for_track.append(b)
                    person_confs_for_track.append(s)
                else:
                    final_boxes.append(b)
                    final_confs.append(s)
                    final_clss.append(PHONE_CLASS)

        # Track persons with persistent IoU IDs
        tids = self._iou_tracker.update(person_boxes_for_track)
        all_boxes = person_boxes_for_track + final_boxes
        all_confs = person_confs_for_track + final_confs
        all_clss = [PERSON_CLASS] * len(person_boxes_for_track) + final_clss
        all_ids = tids + [0] * len(final_boxes)

        if not all_boxes:
            return _OrtResult(None)

        return _OrtResult(_OrtBoxes(
            np.array(all_boxes, dtype=np.float32),
            np.array(all_confs, dtype=np.float32),
            np.array(all_clss, dtype=np.int32),
            np.array(all_ids, dtype=np.int32),
        ))

    def track_frame(self, frame: np.ndarray, conf: float = 0.25):
        """Run detection + tracking on a single frame using GPU DirectML or CPU fallback."""
        if self._ort_sess is not None:
            return self._run_ort(frame, conf)
        import torch
        dev = 'cuda:0' if self.device == 'cuda:0' else 'cpu'
        with torch.inference_mode():
            results = self.model.track(
                source=frame,
                classes=[PERSON_CLASS, PHONE_CLASS],
                conf=conf,
                persist=True,
                tracker="tracker_config.yaml",
                verbose=False,
                device=dev,
                imgsz=320,
            )
        return results[0]

    def extract_detections(self, result) -> Tuple[List[Tuple[int, List[float], float]], List[Tuple[List[float], float]]]:
        """
        Extracts person tracks and phone detections from YOLO tracking result.
        Returns:
            people: List of (track_id, [x1, y1, x2, y2], confidence)
            phones: List of ([x1, y1, x2, y2], confidence)
        """
        people: List[Tuple[int, List[float], float]] = []
        phones: List[Tuple[List[float], float]] = []

        if result.boxes is None or result.boxes.id is None:
            if result.boxes is not None:
                clss = result.boxes.cls.int().tolist() if result.boxes.cls is not None else []
                confs = result.boxes.conf.tolist() if result.boxes.conf is not None else []
                xyxys = result.boxes.xyxy.tolist() if result.boxes.xyxy is not None else []
                for cls, conf, box in zip(clss, confs, xyxys):
                    if cls == PHONE_CLASS:
                        phones.append((box, conf))
            return people, phones

        clss = result.boxes.cls.int().tolist() if result.boxes.cls is not None else []
        confs = result.boxes.conf.tolist() if result.boxes.conf is not None else []
        xyxys = result.boxes.xyxy.tolist() if result.boxes.xyxy is not None else []
        ids = result.boxes.id.int().tolist()

        for tid, cls, conf, box in zip(ids, clss, confs, xyxys):
            if cls == PERSON_CLASS:
                people.append((tid, box, conf))
            elif cls == PHONE_CLASS:
                phones.append((box, conf))

        return people, phones

    @staticmethod
    def match_phones_to_people(
        people: List[Tuple[int, List[float], float]],
        phones: List[Tuple[List[float], float]]
    ) -> Set[int]:
        """
        Matches detected phones to nearest tracked person.
        Returns set of person track IDs using phones.
        """
        people_with_phone: Set[int] = set()

        for pbox, _ in phones:
            best_tid, best_dist = None, float('inf')
            pcx, pcy = box_center(pbox)

            for tid, box, _ in people:
                if not phone_near_person(box, pbox):
                    continue
                bcx, bcy = box_center(box)
                d = (pcx - bcx) ** 2 + (pcy - bcy) ** 2
                if d < best_dist:
                    best_dist, best_tid = d, tid

            if best_tid is not None:
                people_with_phone.add(best_tid)

        return people_with_phone


if __name__ == '__main__':
    print("=" * 60)
    print("DissTraqt YOLO Tracker Engine Self-Test")
    print("=" * 60)
    engine = YOLOTrackerEngine()
    print("✓ YOLOTrackerEngine initialized successfully!")
    print("=" * 60)

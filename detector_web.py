"""
DissTraqt Web-Integrated Detector Engine
Architecture:
  - _CameraReader   : reads camera at 30 FPS, puts raw frames in TWO size-1 queues
  - _YoloWorker     : pulls from yolo_q, runs YOLO+MediaPipe, updates cached detector state
  - _StreamWorker   : pulls from stream_q (sole consumer), draws cached annotations, pushes JPEG
  - _ConfigPoller   : polls /api/config every 0.3s, signals camera source change via threading.Event
                      Switch events are LOCKED OUT during camera open to prevent race.

GPU: uses CUDA if onnxruntime-gpu is configured; falls back to CPU torch.
Process: set to HIGH priority for smooth real-time performance.
"""

import sys
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── Set process to HIGH priority for real-time performance ──────────────────
try:
    import ctypes
    import os
    handle = ctypes.windll.kernel32.OpenProcess(0x0200 | 0x0400, False, os.getpid())
    ctypes.windll.kernel32.SetPriorityClass(handle, 0x80)  # HIGH_PRIORITY_CLASS
    ctypes.windll.kernel32.CloseHandle(handle)
    print("🚀 Process priority set to HIGH")
except Exception as e:
    print(f"⚠️  Could not set process priority: {e}")

# ── Max out PyTorch CPU threading ────────────────────────────────────────────
try:
    import torch
    import os as _os
    _cpu = _os.cpu_count() or 4
    torch.set_num_threads(_cpu)
    torch.set_num_interop_threads(max(2, _cpu // 2))
    torch.set_grad_enabled(False)
    print(f"⚡ PyTorch: {_cpu} intra-op threads, grad disabled")
except Exception as e:
    print(f"⚠️  PyTorch config: {e}")

import time
import base64
import queue
import threading
from typing import Optional, List

import cv2
import requests

import config
from detector.detector_core import DistractionDetectorCore


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------

_last_api_error_time = 0.0


def _send_violation(api_base, person_id, event_type, duration, frame=None):
    global _last_api_error_time
    frame_b64 = None
    if frame is not None:
        try:
            _, buf = cv2.imencode('.jpg', frame)
            frame_b64 = base64.b64encode(buf).decode('utf-8')
        except Exception:
            pass
    try:
        requests.post(f'{api_base}/test/add-violation',
                      json={'person_id': person_id, 'event_type': event_type,
                            'duration': duration, 'frame': frame_b64},
                      timeout=2)
        print(f"✓ VIOLATION: Person {person_id} | {event_type.upper()} | {duration:.1f}s")
    except requests.exceptions.ConnectionError:
        now = time.time()
        if now - _last_api_error_time > 10.0:
            print("⚠️  API disconnected")
            _last_api_error_time = now
    except Exception:
        pass


def _send_heartbeat(api_base, count, ids):
    try:
        requests.post(f'{api_base}/update-state',
                      json={'active_people_count': count, 'active_person_ids': ids},
                      timeout=0.5)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Async JPEG uploader → Flask /api/update-frame
# ---------------------------------------------------------------------------

class _FrameUploader:
    """Non-blocking: always keeps only the latest frame pending, drops old ones."""
    def __init__(self, api_base: str):
        self._url = f"{api_base}/update-frame"
        self._sess = requests.Session()
        self._lock = threading.Condition()
        self._pending: Optional[bytes] = None
        self._stop = False
        threading.Thread(target=self._run, daemon=True, name="FrameUploader").start()

    def push_raw(self, jpeg_bytes: bytes):
        with self._lock:
            self._pending = jpeg_bytes
            self._lock.notify()

    def push_frame(self, frame, width=640, quality=72):
        try:
            h, w = frame.shape[:2]
            if w > width:
                frame = cv2.resize(frame, (width, int(h * width / w)),
                                   interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                self.push_raw(buf.tobytes())
        except Exception:
            pass

    def _run(self):
        while not self._stop:
            with self._lock:
                while self._pending is None and not self._stop:
                    self._lock.wait(timeout=0.3)
                if self._stop:
                    break
                data, self._pending = self._pending, None
            try:
                self._sess.post(self._url, data=data,
                                headers={'Content-Type': 'image/jpeg'}, timeout=0.4)
            except Exception:
                pass

    def stop(self):
        with self._lock:
            self._stop = True
            self._lock.notify_all()


# ---------------------------------------------------------------------------
# Config poller — fires switch_event when VIDEO_SOURCE changes
# Has a "locked" mode that suppresses events during camera open/switch.
# ---------------------------------------------------------------------------

class _ConfigPoller:
    """Polls /api/config every 0.3s.
    Sets switch_event + new_source on camera change.
    Call lock_switches() during camera open; call ack_switch() when done.
    """
    def __init__(self, api_base: str, initial_source: str):
        self._api = api_base
        self._src = initial_source
        self.switch_event = threading.Event()
        self.new_source: Optional[str] = None
        self._cfg_lock = threading.Lock()
        self._latest: Optional[dict] = None
        self._switch_locked = threading.Event()   # SET = switches suppressed
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="ConfigPoller").start()

    def lock_switches(self):
        """Block switch events from firing (call before camera open)."""
        self._switch_locked.set()

    def unlock_switches(self, current_source: str):
        """Unblock switch events; also absorbs any config change that happened
        while locked so we don't immediately re-fire for the cam we just opened."""
        self._src = current_source
        self.switch_event.clear()
        self.new_source = None
        self._switch_locked.clear()

    def _run(self):
        while not self._stop.is_set():
            try:
                r = requests.get(f"{self._api}/config", timeout=0.8)
                if r.status_code == 200:
                    d = r.json()
                    with self._cfg_lock:
                        self._latest = d
                    ns = str(d.get('VIDEO_SOURCE', self._src))
                    # Only fire if not locked and not already signalled
                    if (ns != self._src
                            and not self._switch_locked.is_set()
                            and not self.switch_event.is_set()):
                        print(f"\n🔄 Camera switch: {self._src} → {ns}")
                        self.new_source = ns
                        self._src = ns
                        self.switch_event.set()
            except Exception:
                pass
            time.sleep(0.3)

    def get_cfg(self) -> Optional[dict]:
        with self._cfg_lock:
            return self._latest

    def ack_switch(self, src: str):
        """Mark switch consumed. Call unlock_switches instead when possible."""
        self._src = src
        self.switch_event.clear()
        self.new_source = None

    def stop(self):
        self._stop.set()


# ---------------------------------------------------------------------------
# Camera reader — pure capture thread
# ---------------------------------------------------------------------------

class _CameraReader:
    """Reads camera at ~30 FPS. Provides two queues: one for YOLO, one for streaming.
    Uses CAP_DSHOW first (<0.7s open on Windows) with fallback to default backend.
    """
    def __init__(self, source):
        self.source = source
        self.yolo_q: queue.Queue = queue.Queue(maxsize=1)
        self.stream_q: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self.cap = self._do_open(source)
        self._t = threading.Thread(target=self._run, daemon=True, name="CamReader")
        self._t.start()

    @staticmethod
    def _do_open(source):
        # Index 0 = Integrated Camera (built-in), Index 1 = USB Camera (external webcam).
        # CAP_DSHOW opens in <0.7s vs 7-20s on MSMF.
        backends = (cv2.CAP_DSHOW, 0) if isinstance(source, int) else (0,)
        for backend in backends:
            cap = cv2.VideoCapture(source, backend) if isinstance(source, int) else cv2.VideoCapture(source)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()
        return None

    @property
    def is_opened(self):
        return self.cap is not None and self.cap.isOpened()

    def _drop_put(self, q: queue.Queue, frame):
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(frame)
        except queue.Full:
            pass

    def _run(self):
        # Guard: cap may be None if open timed out
        if self.cap is None or not self.cap.isOpened():
            return

        # Flush MSMF's internal buffer on startup — MSMF ignores CAP_PROP_BUFFERSIZE
        # and can queue up 10+ stale frames before giving us live ones.
        # Drain quickly (no sleep) until we get a fail or the buffer is empty.
        flush_start = time.monotonic()
        flushed = 0
        while time.monotonic() - flush_start < 1.0:
            ret, _ = self.cap.read()
            if not ret:
                break
            flushed += 1
        if flushed:
            print(f"  [CamReader] flushed {flushed} stale MSMF frames")

        consecutive_failures = 0
        while not self._stop.is_set() and self.is_opened:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures > 30:
                    print("⚠️  Camera read failing repeatedly — stopping reader")
                    break
                time.sleep(0.01)
                continue
            consecutive_failures = 0
            self._drop_put(self.yolo_q, frame)
            self._drop_put(self.stream_q, frame)

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2.0)
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------------------
# YOLO worker — runs inference independently, updates detector cached state
# ---------------------------------------------------------------------------

class _YoloWorker:
    """Consumes from yolo_q, runs YOLO+MediaPipe, updates detector._last_* caches."""
    def __init__(self, yolo_q: queue.Queue, detector: DistractionDetectorCore,
                 cfg, uploader: _FrameUploader, poller: _ConfigPoller, api_base: str):
        self._q = yolo_q
        self._det = detector
        self._cfg = cfg
        self._up = uploader
        self._poller = poller
        self._api = api_base
        self._stop = threading.Event()
        self._frame_count = 0
        self._hb_count = 0
        self._last_violations: List[dict] = []
        self._v_lock = threading.Lock()
        self._t = threading.Thread(target=self._run, daemon=True, name="YoloWorker")
        self._t.start()

    def update_cfg(self, cfg):
        self._cfg = cfg

    def get_violations_and_clear(self) -> List[dict]:
        with self._v_lock:
            v = self._last_violations
            self._last_violations = []
            return v

    def _run(self):
        while not self._stop.is_set():
            try:
                frame = self._q.get(timeout=0.15)
            except queue.Empty:
                continue

            # Update config from poller
            d = self._poller.get_cfg()
            if d:
                try:
                    new_cfg = config.DistractionConfig.from_dict(d)
                    self._det.update_config(new_cfg)
                    self._cfg = new_cfg
                except Exception:
                    pass

            # YOLO tracking (uses GPU DirectML if available, else CPU fallback)
            try:
                result = self._det.yolo_engine.track_frame(frame, conf=self._cfg.CONF_THRESHOLD)
            except Exception as e:
                print(f"✗ YOLO: {e}")
                continue

            _, violations, states = self._det.process_frame(frame, result)

            with self._v_lock:
                self._last_violations.extend(violations)

            self._frame_count += 1
            self._hb_count += 1
            if self._hb_count >= 15:
                self._hb_count = 0
                active_ids = [
                    s.track_id for s in states.values()
                    if (time.time() - s.last_seen) < 2.0
                ]
                threading.Thread(target=_send_heartbeat,
                                 args=(self._api, len(active_ids), active_ids),
                                 daemon=True).start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Stream worker — SOLE consumer of stream_q → 30 FPS push to uploader
# ---------------------------------------------------------------------------

class _StreamWorker:
    """Consumes from stream_q at ~30 FPS (SOLE CONSUMER — do NOT read stream_q elsewhere).
    Draws cached YOLO boxes and pushes to uploader."""
    def __init__(self, stream_q: queue.Queue, detector: DistractionDetectorCore,
                 uploader: _FrameUploader, raw_source: str):
        self._q = stream_q
        self._det = detector
        self._up = uploader
        self._src = raw_source
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True, name="StreamWorker")
        self._t.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                frame = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                annotated = self._det.draw_latest_annotations(frame)
                cv2.putText(annotated, f"CAM {self._src} | DISSTRAQT",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 220, 255), 2)
                self._up.push_frame(annotated, width=640, quality=72)
            except Exception:
                pass

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("DissTraqt Web-Integrated Detector Engine")
    print("=" * 60)

    cfg = config.load_config()
    print(f"📋 Thresholds — Phone:{cfg.PHONE_THRESHOLD_SEC}s Gaze:{cfg.GAZE_AWAY_THRESHOLD_SEC}s Head:{cfg.HEAD_DOWN_THRESHOLD_SEC}s")
    print(f"📷 Source: {cfg.VIDEO_SOURCE} | 🌐 API: {cfg.API_BASE}")

    # Connect to dashboard
    if cfg.WEB_API_ENABLED:
        for attempt in range(5):
            try:
                r = requests.get(f"{cfg.API_BASE}/summary", timeout=2)
                if r.status_code == 200:
                    print(f"✓ Dashboard connected at {cfg.API_BASE}")
                    break
            except Exception:
                pass
            print(f"  Waiting for dashboard... ({attempt+1}/5)")
            time.sleep(1.5)
        else:
            print("⚠️  Dashboard offline — continuing without it")

    detector = DistractionDetectorCore(cfg)
    print("✓ YOLO + MediaPipe detector ready.")

    uploader = _FrameUploader(cfg.API_BASE) if cfg.WEB_API_ENABLED else None
    raw_source = str(cfg.VIDEO_SOURCE)
    poller = _ConfigPoller(cfg.API_BASE, raw_source) if cfg.WEB_API_ENABLED else None

    # Workers are referenced in finally block — initialise to None so finally is safe
    stream_w = None
    yolo_w = None
    reader = None

    try:
        while True:
            # -- Resolve source --
            src = raw_source
            if src.isdigit():
                video_source = int(src)
            elif Path(src).exists():
                video_source = src
            else:
                print(f"⚠️ '{src}' not found, using cam 0")
                video_source = 0
                src = "0"

            # Lock out further config-poller switch events BEFORE we start opening
            if poller:
                poller.lock_switches()

            print(f"\n🚀 Opening camera {video_source} ...")
            reader = _CameraReader(video_source)

            if not reader.is_opened:
                reader.stop()
                print(f"❌ Cannot open camera {video_source}. Retry in 2s...")
                # Absorb any queued switch so we don't double-switch
                if poller:
                    poller.unlock_switches(src)
                time.sleep(2.0)
                # Check if a valid switch came in while we waited
                if poller and poller.switch_event.is_set():
                    raw_source = poller.new_source
                    poller.ack_switch(raw_source)
                continue

            print(f"✓ Camera {video_source} open — streaming at 30 FPS, YOLO at ~16 FPS")

            # Reset YOLO tracker state on new camera
            detector.yolo_engine.reset_tracker()

            # Unlock poller NOW — camera is open and stable
            # This absorbs any switch event that fired during open
            if poller:
                poller.unlock_switches(src)

            # Start workers — _StreamWorker is SOLE consumer of stream_q
            yolo_w = _YoloWorker(reader.yolo_q, detector, cfg, uploader, poller, cfg.API_BASE)
            stream_w = _StreamWorker(reader.stream_q, detector, uploader, src)

            # Main thread: violation dispatch + switch detection
            # NO queue reads here — that's _StreamWorker's job
            while True:
                # Camera switch check
                if poller and poller.switch_event.is_set():
                    new_src = poller.new_source
                    print(f"⚡ Switch → camera {new_src}")
                    break

                # Dispatch violations detected by YOLO worker
                for v in yolo_w.get_violations_and_clear():
                    if cfg.WEB_API_ENABLED:
                        threading.Thread(
                            target=_send_violation,
                            args=(cfg.API_BASE, v['person_id'], v['event_type'], v['duration']),
                            daemon=True
                        ).start()

                time.sleep(0.05)  # 20 Hz poll — no camera reads in main thread

            # -- Camera switch: clean shutdown --
            stream_w.stop()
            yolo_w.stop()
            reader.stop()
            stream_w = yolo_w = reader = None

            raw_source = poller.new_source or raw_source
            poller.ack_switch(raw_source)

            # Reset tracker state
            detector.yolo_engine.reset_tracker()

            time.sleep(0.2)
            # Continue outer loop → open new camera

    except KeyboardInterrupt:
        print("\n👋 Quit.")
    except Exception as e:
        print(f"\n❌ Fatal: {e}")
        import traceback
        traceback.print_exc()
    finally:
        for w in (stream_w, yolo_w, reader):
            if w is not None:
                try:
                    w.stop()
                except Exception:
                    pass
        if poller:
            poller.stop()
        if uploader:
            uploader.stop()
        detector.close()
        cv2.destroyAllWindows()
        print("\n" + "=" * 60)
        print("✓ Detector stopped.")
        print("=" * 60)


if __name__ == '__main__':
    main()

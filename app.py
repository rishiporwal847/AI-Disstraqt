"""
DissTraqt Web Dashboard Backend - Flask API

Provides endpoints for:
- Video processing and frame capture
- Real-time monitoring data
- Violation reports
- Person tracking visualization
"""

from flask import Flask, render_template, jsonify, request, send_file, send_from_directory, Response
from flask_cors import CORS
import json
import os
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
import threading
import time
from collections import deque
from dataclasses import dataclass, asdict
import sys
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Ensure project root directory is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import base64
from io import BytesIO
from PIL import Image
import config

app = Flask(__name__)
CORS(app)

# Load configuration
system_config = config.load_config()

# ============= CONFIGURATION =============
DATA_DIR = Path("./dashboard_data")
DATA_DIR.mkdir(exist_ok=True)

SCREENSHOTS_DIR = DATA_DIR / "screenshots"
SCREENSHOTS_DIR.mkdir(exist_ok=True)

REPORTS_DIR = DATA_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# ============= DATA CLASSES =============

@dataclass
class ViolationEvent:
    """Records a single violation event"""
    person_id: int
    event_type: str  # 'phone', 'gaze_away', 'head_down'
    timestamp: float
    duration: float
    screenshot_path: str = None
    
    def to_dict(self):
        return asdict(self)


@dataclass
class PersonReport:
    """Summary report for a person"""
    person_id: int
    total_phone_events: int = 0
    total_phone_duration: float = 0.0
    total_gaze_events: int = 0
    total_gaze_duration: float = 0.0
    total_head_events: int = 0
    total_head_duration: float = 0.0
    violations: list = None
    
    def __post_init__(self):
        if self.violations is None:
            self.violations = []
    
    @property
    def total_violations(self):
        return len(self.violations)
    
    @property
    def distraction_score(self):
        """0-100 score of total distraction"""
        return min(100, (self.total_phone_events * 10 + 
                        self.total_gaze_events * 5 + 
                        self.total_head_events * 5))
    
    def to_dict(self):
        return {
            'person_id': self.person_id,
            'total_phone_events': self.total_phone_events,
            'total_phone_duration': round(self.total_phone_duration, 2),
            'total_gaze_events': self.total_gaze_events,
            'total_gaze_duration': round(self.total_gaze_duration, 2),
            'total_head_events': self.total_head_events,
            'total_head_duration': round(self.total_head_duration, 2),
            'total_violations': self.total_violations,
            'distraction_score': self.distraction_score,
            'violations': [v.to_dict() if isinstance(v, ViolationEvent) else v for v in self.violations]
        }


# ============= GLOBAL STATE =============

class MonitoringState:
    def __init__(self):
        self.people_reports: dict = {}  # person_id -> PersonReport
        self.current_frame = None
        self.current_frame_time = None
        self.session_start_time = None
        self.processing = False
        self.active_people_count = 0
        self.active_person_ids = []
        self.last_heartbeat = 0.0
        self.latest_jpeg_bytes = None
        self.frame_seq = 0
        self.frame_cond = threading.Condition()
        self.lock = threading.Lock()
    
    def add_violation(self, person_id, event_type, duration, screenshot_path=None):
        """Record a violation event"""
        with self.lock:
            if person_id not in self.people_reports:
                self.people_reports[person_id] = PersonReport(person_id=person_id)
            
            report = self.people_reports[person_id]
            violation = ViolationEvent(
                person_id=person_id,
                event_type=event_type,
                timestamp=time.time(),
                duration=duration,
                screenshot_path=screenshot_path
            )
            
            report.violations.append(violation)
            
            # Update counters
            if event_type == 'phone':
                report.total_phone_events += 1
                report.total_phone_duration += duration
            elif event_type == 'gaze_away':
                report.total_gaze_events += 1
                report.total_gaze_duration += duration
            elif event_type == 'head_down':
                report.total_head_events += 1
                report.total_head_duration += duration
    
    def get_summary(self):
        """Get current monitoring summary, combining active tracker metrics with registered violations"""
        with self.lock:
            now = time.time()
            is_active = (now - self.last_heartbeat) < 8.0
            active_count = self.active_people_count if is_active else 0
            active_ids = self.active_person_ids if is_active else []
            
            combined_people = []
            seen_ids = set()
            
            for r in self.people_reports.values():
                combined_people.append(r.to_dict())
                seen_ids.add(r.person_id)
                
            for pid in active_ids:
                if pid not in seen_ids:
                    combined_people.append({
                        'person_id': pid,
                        'total_phone_events': 0,
                        'total_phone_duration': 0.0,
                        'total_gaze_events': 0,
                        'total_gaze_duration': 0.0,
                        'total_head_events': 0,
                        'total_head_duration': 0.0,
                        'total_violations': 0,
                        'distraction_score': 0,
                        'violations': []
                    })
                    seen_ids.add(pid)
            
            total_people = active_count if is_active else len(self.people_reports)
            
            return {
                'session_start': self.session_start_time,
                'total_people': total_people,
                'active_people': active_count,
                'detector_online': is_active,
                'total_violations': sum(r.total_violations for r in self.people_reports.values()),
                'people': combined_people,
                'live_view_path': getattr(self, 'live_view_path', None)
            }
    
    def save_screenshot(self, frame, person_id, event_type):
        """Save screenshot of violation"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"person_{person_id}_{event_type}_{timestamp}.jpg"
        filepath = SCREENSHOTS_DIR / filename
        
        cv2.imwrite(str(filepath), frame)
        return str(filepath.relative_to(DATA_DIR))
    
    def reset(self):
        """Reset monitoring state"""
        with self.lock:
            self.people_reports.clear()
            self.active_people_count = 0
            self.active_person_ids = []
            self.session_start_time = time.time()


monitor_state = MonitoringState()
monitor_state.session_start_time = time.time()


# ============= FLASK ROUTES =============

@app.route('/')
def index():
    """Serve main dashboard"""
    return render_template('dashboard.html')


@app.route('/api/summary')
def get_summary():
    """Get current monitoring summary"""
    return jsonify(monitor_state.get_summary())


@app.route('/api/person/<int:person_id>')
def get_person_details(person_id):
    """Get detailed report for a person"""
    with monitor_state.lock:
        if person_id in monitor_state.people_reports:
            return jsonify(monitor_state.people_reports[person_id].to_dict())
        return jsonify({'error': 'Person not found'}), 404


@app.route('/api/violations')
def get_violations():
    """Get all violations"""
    with monitor_state.lock:
        all_violations = []
        for report in monitor_state.people_reports.values():
            for violation in report.violations:
                v_dict = violation.to_dict() if isinstance(violation, ViolationEvent) else violation
                all_violations.append(v_dict)
        
        # Sort by timestamp
        all_violations.sort(key=lambda x: x['timestamp'], reverse=True)
        return jsonify(all_violations)


@app.route('/api/violations/type/<event_type>')
def get_violations_by_type(event_type):
    """Get violations of a specific type"""
    with monitor_state.lock:
        violations = []
        for report in monitor_state.people_reports.values():
            for violation in report.violations:
                v_dict = violation.to_dict() if isinstance(violation, ViolationEvent) else violation
                if v_dict['event_type'] == event_type:
                    violations.append(v_dict)
        
        violations.sort(key=lambda x: x['timestamp'], reverse=True)
        return jsonify(violations)


def _get_statistics_data():
    """Helper to compute statistics data dictionary safely"""
    with monitor_state.lock:
        stats = {
            'total_people_tracked': len(monitor_state.people_reports),
            'phone_violations': sum(r.total_phone_events for r in monitor_state.people_reports.values()),
            'gaze_violations': sum(r.total_gaze_events for r in monitor_state.people_reports.values()),
            'head_violations': sum(r.total_head_events for r in monitor_state.people_reports.values()),
            'avg_distraction_score': 0.0,
            'most_distracted_person': None,
            'session_duration_minutes': round((time.time() - monitor_state.session_start_time) / 60, 2)
        }
        
        if monitor_state.people_reports:
            scores = [r.distraction_score for r in monitor_state.people_reports.values()]
            stats['avg_distraction_score'] = round(sum(scores) / len(scores), 1)
            
            most_distracted = max(monitor_state.people_reports.values(), 
                                 key=lambda r: r.distraction_score)
            stats['most_distracted_person'] = {
                'id': most_distracted.person_id,
                'score': most_distracted.distraction_score
            }
        
        return stats


@app.route('/api/statistics')
def get_statistics():
    """Get statistical summary"""
    return jsonify(_get_statistics_data())


@app.route('/api/report/export', methods=['GET', 'POST'])
def export_report():
    """Export full report as JSON"""
    report_data = {
        'generated_at': datetime.now().isoformat(),
        'session_duration_minutes': round((time.time() - monitor_state.session_start_time) / 60, 2),
        'summary': monitor_state.get_summary(),
        'statistics': _get_statistics_data()
    }
    
    # Save to file
    filename = f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    filepath = REPORTS_DIR / filename
    
    with open(filepath, 'w') as f:
        json.dump(report_data, f, indent=2)
    
    return jsonify({
        'status': 'success',
        'file': filename,
        'path': str(filepath),
        'report': report_data
    })


@app.route('/api/reports', methods=['GET'])
def list_reports():
    """List all exported JSON reports"""
    reports = []
    for p in sorted(REPORTS_DIR.glob('*.json'), key=lambda f: f.stat().st_mtime, reverse=True):
        stat = p.stat()
        reports.append({
            'file': p.name,
            'size_bytes': stat.st_size,
            'modified_at': datetime.fromtimestamp(stat.st_mtime).isoformat()
        })
    return jsonify(reports)


@app.route('/api/reports/<filename>', methods=['GET'])
def get_report(filename):
    """Get a specific exported report JSON"""
    safe_name = Path(filename).name
    filepath = REPORTS_DIR / safe_name
    if not filepath.exists() or filepath.suffix.lower() != '.json':
        return jsonify({'error': 'Report not found'}), 404
    with open(filepath, 'r', encoding='utf-8') as f:
        return jsonify(json.load(f))


@app.route('/api/reports/<filename>/download', methods=['GET'])
def download_report(filename):
    """Download a specific exported report JSON to the user's system"""
    safe_name = Path(filename).name
    filepath = REPORTS_DIR / safe_name
    if not filepath.exists() or filepath.suffix.lower() != '.json':
        return jsonify({'error': 'Report not found'}), 404
    return send_file(filepath, as_attachment=True, download_name=safe_name, mimetype='application/json')


@app.route('/dashboard_data/<path:path>')
def serve_dashboard_data(path):
    """Serve files from dashboard data directory (like screenshots and reports)"""
    return send_from_directory(DATA_DIR, path)


@app.route('/api/update-frame', methods=['POST'])
def update_frame_raw():
    """Fast binary JPEG frame ingest for smooth MJPEG live streaming (no disk I/O)"""
    jpeg_bytes = request.get_data()
    if jpeg_bytes:
        with monitor_state.frame_cond:
            monitor_state.latest_jpeg_bytes = jpeg_bytes
            monitor_state.frame_seq += 1
            monitor_state.frame_cond.notify_all()
    return ('', 204)


@app.route('/api/video_feed')
def video_feed():
    """Real-time MJPEG stream of the annotated detector feed.
    On timeout (camera switch gap / no new frames), re-sends last known frame
    so the browser connection stays alive and doesn't freeze.
    """
    def generate():
        last_seq = -1
        last_frame_bytes = None
        while True:
            with monitor_state.frame_cond:
                monitor_state.frame_cond.wait_for(
                    lambda: monitor_state.frame_seq != last_seq and monitor_state.latest_jpeg_bytes is not None,
                    timeout=0.5  # Short timeout — re-send last frame to keep connection alive
                )
                new_frame = (
                    monitor_state.latest_jpeg_bytes is not None
                    and monitor_state.frame_seq != last_seq
                )
                if new_frame:
                    last_frame_bytes = monitor_state.latest_jpeg_bytes
                    last_seq = monitor_state.frame_seq

            # On timeout (camera switching / stall) re-send last known frame
            # so browser img tag doesn't freeze waiting for next chunk
            if last_frame_bytes is not None:
                yield (
                    b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + last_frame_bytes + b'\r\n'
                )

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/update-state', methods=['POST'])
def update_state():
    """Endpoint for detector to send real-time tracking metrics (heartbeat) and optional live view frame"""
    data = request.json or {}
    active_people_count = data.get('active_people_count', 0)
    active_person_ids = data.get('active_person_ids', [])
    frame_b64 = data.get('frame', None)
    
    with monitor_state.lock:
        monitor_state.active_people_count = active_people_count
        monitor_state.active_person_ids = active_person_ids
        monitor_state.last_heartbeat = time.time()
        
        if frame_b64:
            try:
                img_data = base64.b64decode(frame_b64)
                with monitor_state.frame_cond:
                    monitor_state.latest_jpeg_bytes = img_data
                    monitor_state.frame_seq += 1
                    monitor_state.frame_cond.notify_all()
                filepath = SCREENSHOTS_DIR / "live_view.jpg"
                with open(filepath, 'wb') as f:
                    f.write(img_data)
                monitor_state.live_view_path = str(filepath.relative_to(DATA_DIR))
            except Exception as e:
                print(f"Error saving live view: {e}")
        
    return jsonify({'status': 'success'})


@app.route('/api/test/add-violation', methods=['POST'])
def test_add_violation():
    """Test endpoint: Add a sample violation, decoding optional base64 frame for screenshot"""
    data = request.json or {}
    person_id = data.get('person_id', 1)
    event_type = data.get('event_type', 'phone')
    duration = data.get('duration', 10.0)
    frame_b64 = data.get('frame', None)
    
    screenshot_path = None
    if frame_b64:
        try:
            # Decode base64 frame
            img_data = base64.b64decode(frame_b64)
            img = Image.open(BytesIO(img_data))
            # Convert PIL image to BGR numpy array for OpenCV
            frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            
            # Save screenshot
            screenshot_path = monitor_state.save_screenshot(frame, person_id, event_type)
        except Exception as e:
            print(f"Error saving screenshot: {e}")
            
    monitor_state.add_violation(person_id, event_type, duration, screenshot_path=screenshot_path)
    
    return jsonify({
        'status': 'success',
        'message': f'Added {event_type} violation for person {person_id}',
        'screenshot_path': screenshot_path
    })


@app.route('/api/reset', methods=['POST'])
def reset_monitoring():
    """Reset monitoring state"""
    monitor_state.reset()
    return jsonify({'status': 'success', 'message': 'Monitoring state reset'})


@app.route('/api/config', methods=['GET', 'POST'])
def handle_config():
    """Get or update system distraction detection configuration parameters"""
    global system_config
    if request.method == 'POST':
        data = request.json or {}
        merged = system_config.to_dict()
        merged.update(data)
        system_config = config.DistractionConfig.from_dict(merged)
        config.save_config(system_config)
        return jsonify({
            'status': 'success',
            'message': 'Configuration updated successfully',
            'config': system_config.to_dict()
        })
    else:
        # Reload latest config from disk
        system_config = config.load_config()
        return jsonify(system_config.to_dict())


@app.route('/api/cameras', methods=['GET'])
def list_cameras():
    """Return camera list with real Windows device names, no blocking probe."""
    current = str(config.load_config().VIDEO_SOURCE)

    # Real device names detected from Windows PnP (Get-PnpDevice -Class Camera)
    # Index order matches cv2.VideoCapture(N) enumeration on this machine
    _CAM_NAMES = {
        '0': 'Integrated Camera (Built-in)',
        '1': 'USB Camera (Webcam)',
        '2': 'PC Camera (Secondary)',
    }
    _CAM_AVAILABLE = {'0': True, '1': True, '2': False}

    cameras = [
        {
            'id': cid,
            'label': f'Cam {cid} — {name}',
            'available': _CAM_AVAILABLE.get(cid, False),
            'active': (current == cid)
        }
        for cid, name in _CAM_NAMES.items()
    ]
    return jsonify({'current': current, 'cameras': cameras})


@app.route('/api/camera', methods=['POST'])
def switch_camera():
    """Switch active camera VIDEO_SOURCE"""
    global system_config
    data = request.json or {}
    source = str(data.get('source', '0')).strip()
    merged = system_config.to_dict()
    merged['VIDEO_SOURCE'] = source
    system_config = config.DistractionConfig.from_dict(merged)
    config.save_config(system_config)
    return jsonify({
        'status': 'success',
        'video_source': source,
        'message': f'Switched camera source to {source}'
    })


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'people_tracked': len(monitor_state.people_reports)
    })


# ============= ERROR HANDLERS =============

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Not found'}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': 'Server error', 'message': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("DissTraqt Dashboard Server Starting")
    print("="*60)
    print(f"📊 Dashboard URL: http://localhost:5000")
    print(f"📁 Data Directory: {DATA_DIR.absolute()}")
    print(f"📸 Screenshots: {SCREENSHOTS_DIR.absolute()}")
    print(f"📄 Reports: {REPORTS_DIR.absolute()}")
    print("="*60 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True, use_reloader=False)

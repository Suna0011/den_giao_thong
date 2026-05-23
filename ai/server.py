"""
SmartTraffic AI Server
Chạy: python server.py   (hoặc dùng start.bat ở thư mục gốc)
Dashboard: http://localhost:8000
ESP32: GET http://<IP_MAY_TINH>:8000/status mỗi 1 giây
"""

import asyncio
import cv2
import json
import time
import threading
import numpy as np
from contextlib import asynccontextmanager
from pathlib import Path
from collections import defaultdict, deque
from ultralytics import YOLO
from pydantic import BaseModel
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
import uvicorn

# ─── Thư mục upload ──────────────────────────────────────────────────────────
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# ─── Class YOLO là phương tiện ───────────────────────────────────────────────
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CLASS_COLORS    = {2: (255, 200, 0), 3: (0, 200, 255), 5: (200, 0, 255), 7: (0, 255, 200)}

# ─── ROI (vùng quan sát) ─────────────────────────────────────────────────────
_DEFAULT_ROIS = {
    "north": (0.3,  0.0,  0.7,  0.45),
    "south": (0.3,  0.55, 0.7,  1.0),
    "east":  (0.55, 0.3,  1.0,  0.7),
    "west":  (0.0,  0.3,  0.45, 0.7),
}
_ROI_CONFIG = Path(__file__).parent / "roi_config.json"

ROI_COLORS = {
    "north": (0, 255, 80),
    "south": (255, 80, 0),
    "east":  (0, 100, 255),
    "west":  (255, 0, 220),
}


def _load_rois() -> dict:
    if _ROI_CONFIG.exists():
        with open(_ROI_CONFIG, encoding="utf-8") as f:
            data = json.load(f)
        rois = {d: tuple(v) for d, v in data.items()}
        print(f"Đã tải ROI từ roi_config.json: {list(rois.keys())}")
        return rois
    print("Dùng ROI mặc định (chạy roi_setup.py để tùy chỉnh)")
    return _DEFAULT_ROIS


ROIS = _load_rois()

# ─── Tham số chu kỳ đèn ──────────────────────────────────────────────────────
MIN_GREEN             = 15
MAX_GREEN             = 60
YELLOW_DURATION       = 3
NEXT_PHASE_CALC_DELAY = 4

PHASE_ORDER = ["north_south", "east_west"]
PHASE_PAIRS = {
    "north_south": ["north", "south"],
    "east_west":   ["east",  "west"],
}

# ─── Trạng thái toàn cục ─────────────────────────────────────────────────────
model: YOLO | None = None

processing_lock   = threading.Lock()
processing_status = {"running": False, "progress": 0, "message": "Chờ video"}

traffic_state_lock = threading.Lock()
traffic_state: dict = {
    "vehicle_counts":    {d: 0  for d in ROIS},
    "recommended_cycle": {d: 20 for d in ROIS},
    "phase_idx":         0,
    "phase_state":       "green",
    "phase_remaining":   20,
    "phase_elapsed":     0,
    "next_phase_green":  None,
}

# MJPEG stream: frame được annotate gần nhất
stream_lock       = threading.Lock()
stream_frame_jpg: bytes | None = None


# ─── Logic đèn ───────────────────────────────────────────────────────────────
def calc_green(count: int) -> int:
    """Giờ xanh = 20 + xe × 0.9  (kẹp [15, 60])."""
    return max(MIN_GREEN, min(MAX_GREEN, 20 + round(count * 0.9)))


def _calc_phase_green(phase: str, vehicle_counts: dict) -> int:
    return max(calc_green(vehicle_counts.get(d, 0)) for d in PHASE_PAIRS[phase])


def _build_light_states(phase: str, phase_state: str) -> dict:
    active = set(PHASE_PAIRS[phase])
    return {d: (phase_state if d in active else "red")
            for d in ["north", "south", "east", "west"]}


def countdown_loop() -> None:
    """Vòng lặp đếm ngược pha, chạy trong thread riêng."""
    while True:
        time.sleep(1)
        with traffic_state_lock:
            traffic_state["phase_remaining"] -= 1

            if traffic_state["phase_state"] == "green":
                traffic_state["phase_elapsed"] += 1
                if (traffic_state["phase_elapsed"] >= NEXT_PHASE_CALC_DELAY
                        and traffic_state["next_phase_green"] is None):
                    next_idx   = (traffic_state["phase_idx"] + 1) % len(PHASE_ORDER)
                    next_phase = PHASE_ORDER[next_idx]
                    traffic_state["next_phase_green"] = _calc_phase_green(
                        next_phase, traffic_state["vehicle_counts"]
                    )
                    print(f"[t+4s] Tính trước {next_phase}: "
                          f"{traffic_state['next_phase_green']}s")

            if traffic_state["phase_remaining"] <= 0:
                if traffic_state["phase_state"] == "green":
                    traffic_state["phase_state"]     = "yellow"
                    traffic_state["phase_remaining"] = YELLOW_DURATION
                else:
                    traffic_state["phase_idx"]     = (traffic_state["phase_idx"] + 1) % len(PHASE_ORDER)
                    traffic_state["phase_state"]   = "green"
                    traffic_state["phase_elapsed"] = 0
                    next_phase = PHASE_ORDER[traffic_state["phase_idx"]]
                    if traffic_state["next_phase_green"] is not None:
                        traffic_state["phase_remaining"] = traffic_state["next_phase_green"]
                        traffic_state["next_phase_green"] = None
                    else:
                        traffic_state["phase_remaining"] = _calc_phase_green(
                            next_phase, traffic_state["vehicle_counts"]
                        )

                phase = PHASE_ORDER[traffic_state["phase_idx"]]
                print(f"[{time.strftime('%H:%M:%S')}] "
                      f"{phase} {traffic_state['phase_state']} "
                      f"{traffic_state['phase_remaining']}s")


# ─── Model & xử lý video ─────────────────────────────────────────────────────
def load_model():
    global model
    print("Đang tải model YOLOv8n...")
    model = YOLO("yolov8n.pt")
    print("Model sẵn sàng.")


def _box_in_roi(bx, by, roi, w, h) -> bool:
    x1, y1, x2, y2 = roi
    return x1 * w <= bx <= x2 * w and y1 * h <= by <= y2 * h


def _annotate(frame, results, counts: dict, w: int, h: int) -> np.ndarray:
    """Vẽ ROI, bounding box xe, nhãn số đếm lên frame."""
    overlay = frame.copy()

    # Tô màu mờ cho ROI
    for direction, roi in ROIS.items():
        x1, y1, x2, y2 = int(roi[0]*w), int(roi[1]*h), int(roi[2]*w), int(roi[3]*h)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), ROI_COLORS[direction], -1)
    frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)

    # Viền ROI + nhãn
    for direction, roi in ROIS.items():
        x1, y1, x2, y2 = int(roi[0]*w), int(roi[1]*h), int(roi[2]*w), int(roi[3]*h)
        col = ROI_COLORS[direction]
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        label = f"{direction.upper()}: {counts.get(direction, 0)} xe"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1), (x1 + tw + 8, y1 + th + 8), col, -1)
        cv2.putText(frame, label, (x1 + 4, y1 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # Bounding box xe
    for box in results.boxes:
        cls = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        col  = CLASS_COLORS.get(cls, (255, 255, 255))
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        lbl = f"{VEHICLE_CLASSES.get(cls, '?')} {conf:.0%}"
        cv2.putText(frame, lbl, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    # Timestamp góc trên phải
    ts = time.strftime("%H:%M:%S")
    (tw, th), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(frame, ts, (w - tw - 8, th + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA)

    return frame


def _encode_jpg(frame: np.ndarray) -> bytes:
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes()


def _placeholder_jpg() -> bytes:
    """Frame tối với chữ hướng dẫn, hiện khi chưa có video."""
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    msg1 = "Upload video de xem nhan dien"
    msg2 = "hoac dung Postman / curl"
    cv2.putText(img, msg1, (60, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 80, 80), 1, cv2.LINE_AA)
    cv2.putText(img, msg2, (130, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6,  (60, 60, 60), 1, cv2.LINE_AA)
    return _encode_jpg(img)


def process_video(video_path: str):
    global processing_status, stream_frame_jpg

    with processing_lock:
        processing_status = {"running": True, "progress": 0, "message": "Đang xử lý..."}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        with processing_lock:
            processing_status = {"running": False, "progress": 0, "message": "Không mở được video"}
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    frame_idx    = 0
    processed    = 0
    WINDOW       = 20
    window: dict[str, deque] = {d: deque(maxlen=WINDOW) for d in ROIS}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % 2 != 0:
                continue

            processed += 1
            h, w    = frame.shape[:2]
            results = model(frame, verbose=False,
                            classes=list(VEHICLE_CLASSES.keys()), conf=0.2)[0]

            counts: dict[str, int] = defaultdict(int)
            for box in results.boxes:
                bx = float((box.xyxy[0][0] + box.xyxy[0][2]) / 2)
                by = float((box.xyxy[0][1] + box.xyxy[0][3]) / 2)
                for direction, roi in ROIS.items():
                    if _box_in_roi(bx, by, roi, w, h):
                        counts[direction] += 1

            for d in ROIS:
                window[d].append(counts[d])

            if processed % 10 == 0:
                vehicle_counts = {d: round(sum(window[d]) / len(window[d])) for d in ROIS}
                recommended    = {d: calc_green(vehicle_counts[d]) for d in ROIS}
                with traffic_state_lock:
                    traffic_state["vehicle_counts"]    = vehicle_counts
                    traffic_state["recommended_cycle"] = recommended

            annotated = _annotate(frame, results, counts, w, h)
            with stream_lock:
                stream_frame_jpg = _encode_jpg(annotated)

            with processing_lock:
                processing_status["progress"] = round(frame_idx / total_frames * 100)
                processing_status["message"]  = f"Frame {frame_idx}/{total_frames}"

    except Exception as e:
        print(f"Lỗi xử lý video: {e}")
    finally:
        cap.release()
        with processing_lock:
            processing_status = {"running": False, "progress": 100, "message": "Xong"}
        print(f"Xử lý xong: {video_path}")


# ─── Dashboard HTML ───────────────────────────────────────────────────────────
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SmartTraffic AI – Hà Nội</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
:root{
  --bg:#0d1117;--card:#161b22;--card2:#1c2128;--border:#21262d;--border2:#30363d;
  --blue:#58a6ff;--green:#3fb950;--yellow:#d29922;--red:#f85149;--orange:#f0883e;
  --text:#e6edf3;--text2:#c9d1d9;--muted:#8b949e;--muted2:#6e7681;
  --r:12px;--rs:8px
}
html{font-size:16px}
body{font-family:'Segoe UI',system-ui,sans-serif;background:var(--bg);color:var(--text);min-height:100vh;display:flex;flex-direction:column}
::-webkit-scrollbar{width:5px}::-webkit-scrollbar-track{background:transparent}::-webkit-scrollbar-thumb{background:var(--border2);border-radius:3px}

/* ── Nav ── */
.topnav{background:#0d1117;border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;padding:0 24px;height:52px;flex-shrink:0;position:sticky;top:0;z-index:100}
.nav-brand{font-size:.88rem;font-weight:800;letter-spacing:4px;background:linear-gradient(90deg,#388bfd,#79c0ff);-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text}
.nav-tabs{display:flex;gap:2px;background:var(--card2);border-radius:var(--rs);padding:3px}
.nav-tab{padding:5px 18px;border-radius:6px;font-size:.75rem;font-weight:500;color:var(--muted);cursor:pointer;border:none;background:transparent;transition:all .2s}
.nav-tab.active{background:var(--card);color:var(--text)}
.nav-right{display:flex;align-items:center;gap:8px;font-size:.75rem;color:var(--muted)}
.mdot{width:8px;height:8px;border-radius:50%;flex-shrink:0}.mdot.ok{background:var(--green);box-shadow:0 0 6px var(--green)}.mdot.warn{background:var(--yellow);animation:blink 1.4s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.15}}

/* ── Views ── */
.view{display:none}.view.active{display:block}

/* ── Dashboard layout ── */
.dash-main{padding:22px 24px;display:flex;flex-direction:column;gap:32px;max-width:1700px;margin:0 auto;width:100%}

/* ── Section header ── */
.dash-section{display:flex;flex-direction:column;gap:14px}
.sec-hdr{display:flex;align-items:center;gap:10px;padding-bottom:12px;border-bottom:2px solid var(--border)}
.sec-icon{width:32px;height:32px;border-radius:9px;display:flex;align-items:center;justify-content:center;font-size:1.05rem;flex-shrink:0}
.sec-icon.cam{background:#388bfd18;color:#58a6ff}
.sec-icon.tl{background:#f8514918;color:#f85149}
.sec-icon.ch{background:#3fb95018;color:#3fb950}
.sec-title{font-size:.97rem;font-weight:700;letter-spacing:.2px}
.sec-badge{font-size:.67rem;color:var(--muted);background:var(--card2);padding:2px 11px;border-radius:20px;border:1px solid var(--border2);margin-left:auto}

/* ── Panel ── */
.panel{background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:16px}

/* ── SECTION 1: Nhận diện ── */
.detect-grid{display:grid;grid-template-columns:1fr 320px;gap:14px;align-items:start}
.stream-box{border-radius:9px;overflow:hidden;background:#090c11;aspect-ratio:16/9}
.stream-box img{width:100%;height:100%;display:block;object-fit:cover}
.ctrl-wrap{display:flex;flex-direction:column;gap:0}
.ctrl-block{padding:14px 0}.ctrl-block:first-child{padding-top:0}
.ctrl-label{font-size:.72rem;font-weight:700;color:var(--text2);margin-bottom:9px;display:flex;align-items:center;gap:6px;text-transform:uppercase;letter-spacing:.8px}
.ctrl-divider{height:1px;background:var(--border);margin:2px 0}
.ctrl-input{width:100%;background:var(--card2);border:1px solid var(--border2);color:var(--text);padding:6px 10px;border-radius:7px;font-size:.73rem;margin-bottom:8px;outline:none;transition:border-color .2s}
.ctrl-input:focus{border-color:var(--blue)}
.btn{width:100%;background:linear-gradient(135deg,#1f6feb,#388bfd);color:#fff;border:none;padding:8px;border-radius:7px;cursor:pointer;font-size:.74rem;font-weight:600;transition:opacity .15s}
.btn:hover{opacity:.82}
.sim-grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px}
.sim-item{display:flex;flex-direction:column;gap:3px}
.sim-item label{font-size:.65rem;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.5px}
.sim-item input{background:var(--card2);border:1px solid var(--border2);color:var(--text);padding:5px 8px;border-radius:6px;font-size:.73rem;outline:none;transition:border-color .2s}
.sim-item input:focus{border-color:var(--blue)}
.pmsg{font-size:.65rem;color:var(--muted);margin-top:5px;min-height:14px;line-height:1.5}
.prog-bar{height:4px;background:var(--card2);border-radius:2px;overflow:hidden;margin-top:6px}
.prog-fill{height:100%;background:linear-gradient(90deg,#1f6feb,#58a6ff);width:0%;transition:width .5s;border-radius:2px}
.vmsg-txt{font-size:.62rem;color:var(--muted2);margin-top:4px}

/* ── SECTION 2: Trạng thái giao lộ ── */
.int-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.int-card{background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:21px;transition:border-color .3s}
.int-card.cong{border-color:#d2992244}
.int-card.offline{opacity:.55}
.int-hdr{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:12px;gap:6px}
.int-name{font-size:.77rem;font-weight:600;line-height:1.4}
.sbadge{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;border-radius:20px;font-size:.64rem;font-weight:600;white-space:nowrap;flex-shrink:0}
.sbadge.cong{background:#d2992215;border:1px solid #d2992255;color:#d29922}
.sbadge.norm{background:#3fb95015;border:1px solid #3fb95055;color:#3fb950}
.sbadge.off{background:#8b949e15;border:1px solid #8b949e40;color:#8b949e}
.tl-row{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;margin-bottom:10px}
.tl-col{display:flex;flex-direction:column;align-items:center;gap:3px}
.tl-dir{font-size:.74rem;font-weight:600;color:var(--muted2);letter-spacing:.8px;text-transform:uppercase}
.tl-lamp{background:#090c11;border-radius:10px;border:1px solid #1a2030;padding:10px 16px;display:flex;flex-direction:column;gap:8px;align-items:center}
.bulb{width:26px;height:26px;border-radius:50%;transition:all .3s}.bulb.off{opacity:.08}
.bulb.r{background:#f85149}.bulb.r.on{opacity:1;box-shadow:0 0 7px #f85149,0 0 14px #f8514966}
.bulb.y{background:#d29922}.bulb.y.on{opacity:1;box-shadow:0 0 7px #d29922,0 0 14px #d2992266}
.bulb.g{background:#3fb950}.bulb.g.on{opacity:1;box-shadow:0 0 7px #3fb950,0 0 14px #3fb95066}
.tl-sec{font-size:1.14rem;font-weight:800;line-height:1}
.tl-sec.green{color:#3fb950}.tl-sec.yellow{color:#d29922}.tl-sec.red{color:#f85149}
.tl-veh{font-size:.78rem;color:var(--muted)}
.int-foot{display:flex;justify-content:space-between;align-items:center;padding-top:8px;border-top:1px solid var(--border)}
.int-mode{font-size:.63rem;color:var(--muted);display:flex;align-items:center;gap:4px}
.int-eff{display:flex;align-items:center;gap:6px}
.eff-dot{width:6px;height:6px;border-radius:50%;background:var(--green);box-shadow:0 0 5px var(--green)}.eff-dot.warn{background:var(--orange);box-shadow:0 0 5px var(--orange)}
.eff-pct{font-size:.72rem;font-weight:700}

/* ── SECTION 3: Chart ── */
.chart-full{position:relative;height:240px}
.legend{display:flex;gap:14px;flex-wrap:wrap}
.leg-item{display:flex;align-items:center;gap:5px;font-size:.63rem;color:var(--muted)}
.leg-line{width:22px;height:2px;border-radius:1px}

/* ── Analytics view ── */
.ana-main{padding:22px 24px;display:flex;flex-direction:column;gap:16px;max-width:1700px;margin:0 auto;width:100%}
.kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.kpi-card{background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:14px;display:flex;justify-content:space-between;align-items:flex-start}
.kpi-lbl{font-size:.63rem;color:var(--muted);text-transform:uppercase;letter-spacing:.8px;font-weight:600;margin-bottom:5px}
.kpi-val{font-size:1.75rem;font-weight:800;line-height:1}.kpi-val.blue{color:var(--blue)}.kpi-val.orange{color:var(--orange)}.kpi-val.purple{color:#a371f7}.kpi-val.green{color:var(--green)}
.kpi-sub{font-size:.62rem;color:var(--muted);margin-top:3px}.kpi-trend{color:var(--green);font-weight:600}
.kpi-icon{width:34px;height:34px;border-radius:var(--rs);display:flex;align-items:center;justify-content:center;font-size:.95rem;flex-shrink:0}
.kpi-icon.blue{background:#1f6feb1a}.kpi-icon.orange{background:#f0883e1a}.kpi-icon.purple{background:#a371f71a}.kpi-icon.green{background:#3fb9501a}
.trange{display:flex;align-items:center;gap:6px}.trange span{font-size:.7rem;color:var(--muted)}
.tbtn{padding:3px 14px;border-radius:6px;font-size:.73rem;font-weight:500;border:1px solid var(--border2);background:transparent;color:var(--muted);cursor:pointer;transition:all .15s}
.tbtn.active{background:var(--blue);border-color:var(--blue);color:#fff}
.charts-row{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.chart-lg{position:relative;height:200px}
.eff-table{display:flex;flex-direction:column;gap:7px}
.eff-row{display:flex;align-items:center;gap:10px}
.eff-nm{font-size:.7rem;color:var(--text2);width:230px;flex-shrink:0}
.eff-bw{flex:1;background:var(--card2);height:14px;border-radius:3px;overflow:hidden}
.eff-b{height:100%;border-radius:3px;transition:width .5s}
.eff-pv{font-size:.7rem;font-weight:700;width:33px;text-align:right;flex-shrink:0}

@media(max-width:1280px){.int-grid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:960px){.detect-grid{grid-template-columns:1fr}.kpi-grid{grid-template-columns:repeat(2,1fr)}.charts-row{grid-template-columns:1fr}}
@media(max-width:640px){.int-grid{grid-template-columns:1fr}}
</style>
</head>
<body>

<nav class="topnav">
  <div class="nav-brand">SMARTTRAFFIC HN</div>
  <div class="nav-tabs">
    <button class="nav-tab active" onclick="showView('dash',this)">Dashboard</button>
    <button class="nav-tab" onclick="showView('ana',this)">Phân tích</button>
  </div>
  <div class="nav-right">
    <span class="mdot warn" id="mdot"></span>
    <span id="mst">Model đang tải...</span>
  </div>
</nav>

<!-- ══════════════ DASHBOARD ══════════════ -->
<div class="view active" id="vw-dash">
<div class="dash-main">

  <!-- ▌ MỤC 1 — NHẬN DIỆN ▌ -->
  <section class="dash-section">
    <div class="sec-hdr">
      <div class="sec-icon cam">&#128249;</div>
      <span class="sec-title">Nhận diện</span>
      <span class="sec-badge">YOLOv8n · Đinh Tiên Hoàng</span>
    </div>
      <!-- Controls tại đầu trang, ngang hàng -->
      <div class="panel ctrl-wrap" style="flex-direction:row;gap:24px;align-items:flex-start">
        <div style="flex:1">
          <div class="ctrl-label">&#128253; Tải video lên</div>
          <input type="file" id="vfile" accept=".mp4,.avi,.mov,.mkv,.webm" class="ctrl-input">
          <button class="btn" onclick="uploadVideo()">&#9654; Tải lên &amp; Phân tích</button>
          <div class="pmsg" id="umsg"></div>
          <div class="prog-bar"><div class="prog-fill" id="vprog"></div></div>
          <div class="vmsg-txt" id="vmsg">Chờ video</div>
        </div>
        <div style="width:1px;background:var(--border);align-self:stretch"></div>
        <div style="flex:1">
          <div class="ctrl-label">&#127922; Mô phỏng số xe</div>
          <div class="sim-grid">
            <div class="sim-item"><label>Bắc</label><input type="number" id="sn" value="0" min="0"></div>
            <div class="sim-item"><label>Nam</label><input type="number" id="ss" value="0" min="0"></div>
            <div class="sim-item"><label>Đông</label><input type="number" id="se" value="0" min="0"></div>
            <div class="sim-item"><label>Tây</label><input type="number" id="sw" value="0" min="0"></div>
          </div>
          <button class="btn" onclick="simulate()">&#10003; Áp dụng mô phỏng</button>
          <div class="pmsg" id="smsg"></div>
        </div>
      </div>
      <!-- Stream bên dưới -->
      <div class="panel" style="padding:10px;max-width:77%;margin:0 auto">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:7px;padding:0 4px">
          <span style="font-size:.69rem;font-weight:700;color:var(--green);background:#3fb95015;border:1px solid #3fb95040;padding:2px 12px;border-radius:20px">&#9650; +18% nhận diện</span>
          <span style="font-size:.68rem;color:var(--muted)">Conf: 0.2 &nbsp;&#183;&nbsp; <span style="color:var(--blue)">~25 fps</span></span>
        </div>
        <div class="stream-box"><img src="/stream" alt="Live stream nhận diện xe"></div>
      </div>
  </section>

  <!-- ▌ MỤC 2 — TRẠNG THÁI GIAO LỘ ▌ -->
  <section class="dash-section">
    <div class="sec-hdr">
      <div class="sec-icon tl">&#128677;</div>
      <span class="sec-title">Trạng thái giao lộ</span>
      <span class="sec-badge">6 giao lộ</span>
    </div>
    <div class="int-grid">

      <!-- CARD 1 – dữ liệu thực -->
      <div class="int-card" id="card-main">
        <div class="int-hdr">
          <div class="int-name">Ngã tư Đinh Tiên Hoàng – Tràng Tiền</div>
          <span class="sbadge norm" id="main-sbadge">&#10003; Bình thường</span>
        </div>
        <div class="tl-row">
          <div class="tl-col"><div class="tl-dir">Bắc</div><div class="tl-lamp"><div class="bulb r off" id="n-r"></div><div class="bulb y off" id="n-y"></div><div class="bulb g off" id="n-g"></div></div><div class="tl-sec red" id="n-sec">—</div><div class="tl-veh" id="n-c">0 xe</div></div>
          <div class="tl-col"><div class="tl-dir">Nam</div><div class="tl-lamp"><div class="bulb r off" id="s-r"></div><div class="bulb y off" id="s-y"></div><div class="bulb g off" id="s-g"></div></div><div class="tl-sec red" id="s-sec">—</div><div class="tl-veh" id="s-c">0 xe</div></div>
          <div class="tl-col"><div class="tl-dir">Đông</div><div class="tl-lamp"><div class="bulb r off" id="e-r"></div><div class="bulb y off" id="e-y"></div><div class="bulb g off" id="e-g"></div></div><div class="tl-sec red" id="e-sec">—</div><div class="tl-veh" id="e-c">0 xe</div></div>
          <div class="tl-col"><div class="tl-dir">Tây</div><div class="tl-lamp"><div class="bulb r off" id="w-r"></div><div class="bulb y off" id="w-y"></div><div class="bulb g off" id="w-g"></div></div><div class="tl-sec red" id="w-sec">—</div><div class="tl-veh" id="w-c">0 xe</div></div>
        </div>
        <div class="int-foot">
          <div class="int-mode">&#9881; Tự động <span id="main-cyc" style="color:var(--muted2);margin-left:3px">&#8226; 0 xe/chu kỳ</span></div>
          <div class="int-eff"><div class="eff-dot" id="main-dot"></div><span class="eff-pct" id="main-eff" style="color:var(--green)">—%</span></div>
        </div>
      </div>

      <!-- CARD 2 -->
      <div class="int-card">
        <div class="int-hdr"><div class="int-name">Ngã tư Kim Mã – Nguyễn Chí Thanh</div><span class="sbadge norm">&#10003; Bình thường</span></div>
        <div class="tl-row" id="tl2"></div>
        <div class="int-foot"><div class="int-mode">&#9881; Tự động <span id="cyc2" style="color:var(--muted2);margin-left:3px">&#8226; 114 xe/chu kỳ</span></div><div class="int-eff"><div class="eff-dot"></div><span class="eff-pct" style="color:#3fb950">85%</span></div></div>
      </div>

      <!-- CARD 3 -->
      <div class="int-card">
        <div class="int-hdr"><div class="int-name">Ngã tư Cầu Giấy – Xuân Thủy</div><span class="sbadge norm">&#10003; Bình thường</span></div>
        <div class="tl-row" id="tl3"></div>
        <div class="int-foot"><div class="int-mode">&#9881; Tự động <span id="cyc3" style="color:var(--muted2);margin-left:3px">&#8226; 77 xe/chu kỳ</span></div><div class="int-eff"><div class="eff-dot"></div><span class="eff-pct" style="color:#3fb950">91%</span></div></div>
      </div>

      <!-- CARD 4 – ùn tắc -->
      <div class="int-card cong">
        <div class="int-hdr"><div class="int-name">Ngã tư Lê Duẩn – Khâm Thiên</div><span class="sbadge cong">&#9651; Ùn tắc</span></div>
        <div class="tl-row" id="tl4"></div>
        <div class="int-foot"><div class="int-mode">&#128100; Thủ công <span id="cyc4" style="color:var(--muted2);margin-left:3px">&#8226; 224 xe/chu kỳ</span></div><div class="int-eff"><div class="eff-dot warn"></div><span class="eff-pct" style="color:#f0883e">48%</span></div></div>
      </div>

      <!-- CARD 5 -->
      <div class="int-card">
        <div class="int-hdr"><div class="int-name">Ngã tư Nguyễn Trãi – Trần Phú</div><span class="sbadge norm">&#10003; Bình thường</span></div>
        <div class="tl-row" id="tl5"></div>
        <div class="int-foot"><div class="int-mode">&#9881; Tự động <span id="cyc5" style="color:var(--muted2);margin-left:3px">&#8226; 97 xe/chu kỳ</span></div><div class="int-eff"><div class="eff-dot"></div><span class="eff-pct" style="color:#d29922">78%</span></div></div>
      </div>

      <!-- CARD 6 – offline -->
      <div class="int-card offline">
        <div class="int-hdr"><div class="int-name">Ngã tư Bạch Mai – Minh Khai</div><span class="sbadge off">&#8855; Ngoài tuyến</span></div>
        <div style="height:72px;display:flex;align-items:center;justify-content:center;color:var(--muted2);font-size:.74rem">Mất kết nối thiết bị</div>
        <div class="int-foot"><div class="int-mode">&#128100; Thủ công <span style="color:var(--muted2);margin-left:3px">&#8226; 0 xe/chu kỳ</span></div><div class="int-eff"><span style="font-size:.63rem;color:var(--muted2)">9m trước</span></div></div>
      </div>

    </div>
  </section>


</div>
</div><!-- /vw-dash -->

<!-- ══════════════ ANALYTICS ══════════════ -->
<div class="view" id="vw-ana">
<div class="ana-main">

  <div class="kpi-grid">
    <div class="kpi-card"><div><div class="kpi-lbl">Tổng xe (theo dõi)</div><div class="kpi-val blue">1.537</div><div class="kpi-sub">12 giờ qua</div></div><div class="kpi-icon blue">&#128664;</div></div>
    <div class="kpi-card"><div><div class="kpi-lbl">Giờ cao điểm</div><div class="kpi-val orange">07:00</div><div class="kpi-sub">Nhiều xe nhất</div></div><div class="kpi-icon orange">&#128336;</div></div>
    <div class="kpi-card"><div><div class="kpi-lbl">Hướng đông đúc nhất</div><div class="kpi-val purple">Bắc</div><div class="kpi-sub">439 xe</div></div><div class="kpi-icon purple">&#128200;</div></div>
    <div class="kpi-card"><div><div class="kpi-lbl">Hiệu suất TB hệ thống</div><div class="kpi-val green">74%</div><div class="kpi-sub"><span class="kpi-trend">&#9650; 5% tuần này</span></div></div><div class="kpi-icon green">&#128202;</div></div>
  </div>

  <div class="trange">
    <span>Khoảng thời gian:</span>
    <button class="tbtn active" onclick="setRange(12,this)">12h</button>
    <button class="tbtn" onclick="setRange(24,this)">24h</button>
  </div>

  <div class="charts-row">
    <div class="panel">
      <div style="font-size:.75rem;font-weight:600;margin-bottom:2px">Lưu lượng theo hướng (Area)</div>
      <div style="font-size:.63rem;color:var(--muted);margin-bottom:10px" id="area-sub">Xu hướng theo giờ – 12h</div>
      <div class="chart-lg"><canvas id="chartArea"></canvas></div>
      <div class="legend" style="justify-content:center;margin-top:8px">
        <div class="leg-item"><div class="leg-line" style="background:#58a6ff"></div>Đông</div>
        <div class="leg-item"><div class="leg-line" style="background:#3fb950"></div>Bắc</div>
        <div class="leg-item"><div class="leg-line" style="background:#d29922"></div>Nam</div>
        <div class="leg-item"><div class="leg-line" style="background:#f0883e"></div>Tây</div>
      </div>
    </div>
    <div class="panel">
      <div style="font-size:.75rem;font-weight:600;margin-bottom:2px">Lưu lượng 6 giờ gần nhất (Bar)</div>
      <div style="font-size:.63rem;color:var(--muted);margin-bottom:10px">So sánh theo giờ gần nhất</div>
      <div class="chart-lg"><canvas id="chartBar"></canvas></div>
    </div>
  </div>

  <div class="panel" style="margin-bottom:28px">
    <div style="font-size:.75rem;font-weight:600;margin-bottom:12px">Hiệu suất từng giao lộ</div>
    <div class="eff-table">
      <div class="eff-row"><div class="eff-nm">Ngã tư Đinh Tiên Hoàng – Tràng Tiền</div><div class="eff-bw"><div class="eff-b" style="width:62%;background:linear-gradient(90deg,#b78105,#d29922)"></div></div><div class="eff-pv" style="color:#d29922">62%</div></div>
      <div class="eff-row"><div class="eff-nm">Ngã tư Kim Mã – Nguyễn Chí Thanh</div><div class="eff-bw"><div class="eff-b" style="width:85%;background:linear-gradient(90deg,#2ea043,#3fb950)"></div></div><div class="eff-pv" style="color:#3fb950">85%</div></div>
      <div class="eff-row"><div class="eff-nm">Ngã tư Cầu Giấy – Xuân Thủy</div><div class="eff-bw"><div class="eff-b" style="width:91%;background:linear-gradient(90deg,#2ea043,#3fb950)"></div></div><div class="eff-pv" style="color:#3fb950">91%</div></div>
      <div class="eff-row"><div class="eff-nm">Ngã tư Lê Duẩn – Khâm Thiên</div><div class="eff-bw"><div class="eff-b" style="width:48%;background:linear-gradient(90deg,#a61d1d,#f85149)"></div></div><div class="eff-pv" style="color:#f85149">48%</div></div>
      <div class="eff-row"><div class="eff-nm">Ngã tư Nguyễn Trãi – Trần Phú</div><div class="eff-bw"><div class="eff-b" style="width:78%;background:linear-gradient(90deg,#b78105,#d29922)"></div></div><div class="eff-pv" style="color:#d29922">78%</div></div>
      <div class="eff-row"><div class="eff-nm">Ngã tư Bạch Mai – Minh Khai</div><div class="eff-bw"><div class="eff-b" style="width:0%"></div></div><div class="eff-pv" style="color:var(--muted)">—</div></div>
    </div>
  </div>

</div>
</div><!-- /vw-ana -->

<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<script>
function showView(name, el) {
  document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
  document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
  document.getElementById('vw-' + name).classList.add('active');
  el.classList.add('active');
  if (name === 'ana' && !anaReady) initAna();
}

function makeTL(id, states, timers, counts) {
  const dirs = ['north','south','east','west'], lbls = ['Bắc','Nam','Đông','Tây'];
  const el = document.getElementById(id); if (!el) return;
  el.innerHTML = dirs.map((d,i) => {
    const st = states[d]||'red', col = st==='green'?'green':st==='yellow'?'yellow':'red';
    const ro=st==='red'?'on':'off', yo=st==='yellow'?'on':'off', go=st==='green'?'on':'off';
    return '<div class="tl-col"><div class="tl-dir">'+lbls[i]+'</div>'+
      '<div class="tl-lamp"><div class="bulb r '+ro+'"></div><div class="bulb y '+yo+'"></div><div class="bulb g '+go+'"></div></div>'+
      '<div class="tl-sec '+col+'">'+(timers[d]||0)+'s</div>'+
      '<div class="tl-veh">'+(counts[d]||0)+' xe</div></div>';
  }).join('');
}
// ── Giả lập động các ngã tư ──
const SIM_DIRS=['north','south','east','west'];
const SIM_PAIRS=[[0,1],[2,3]]; // phase 0: Bắc+Nam, phase 1: Đông+Tây
function simGreen(n){return Math.max(15,Math.min(60,Math.round(20+n*0.9)));}
function simPhaseGreen(s){return Math.max(...SIM_PAIRS[s.phaseIdx].map(i=>simGreen(s.counts[SIM_DIRS[i]])));}
function simRandCounts(s,amp){SIM_DIRS.forEach(d=>{s.counts[d]=Math.max(0,Math.min(80,s.counts[d]+Math.round((Math.random()-.5)*amp)));});}
function simTick(s){
  s.rem--;
  if(s.rem<=0){
    if(s.state==='green'){s.state='yellow';s.rem=3;}
    else{s.phaseIdx=(s.phaseIdx+1)%2;s.state='green';simRandCounts(s,8);s.rem=simPhaseGreen(s);}
  }
}
function simRender(s){
  const active=new Set(SIM_PAIRS[s.phaseIdx].map(i=>SIM_DIRS[i]));
  const states={},timers={};
  SIM_DIRS.forEach(d=>{states[d]=active.has(d)?s.state:'red';timers[d]=s.rem;});
  makeTL(s.id,states,timers,s.counts);
  const total=Object.values(s.counts).reduce((a,b)=>a+b,0);
  const el=document.getElementById(s.cycId);
  if(el)el.textContent='• '+total+' xe/chu kỳ';
}
const simData=[
  {id:'tl2',cycId:'cyc2',phaseIdx:0,state:'green',rem:19,counts:{north:27,south:27,east:28,west:32}},
  {id:'tl3',cycId:'cyc3',phaseIdx:0,state:'green',rem:22,counts:{north:17,south:12,east:18,west:30}},
  {id:'tl4',cycId:'cyc4',phaseIdx:0,state:'green',rem:5, counts:{north:51,south:53,east:63,west:57}},
  {id:'tl5',cycId:'cyc5',phaseIdx:0,state:'green',rem:6, counts:{north:30,south:23,east:26,west:18}},
];
simData.forEach(simRender);
setInterval(()=>simData.forEach(s=>{simTick(s);simRender(s);}),1000);

const DMAP = {north:'n',south:'s',east:'e',west:'w'};
function updateMain(d) {
  const ls = d.light_states, vc = d.vehicle_counts;
  ['north','south','east','west'].forEach(dir => {
    const p = DMAP[dir], st = ls[dir]||'red';
    ['r','y','g'].forEach(c => {
      const on = (st==='red'&&c==='r')||(st==='yellow'&&c==='y')||(st==='green'&&c==='g');
      document.getElementById(p+'-'+c).className = 'bulb '+c+' '+(on?'on':'off');
    });
    const col = st==='green'?'green':st==='yellow'?'yellow':'red';
    const el = document.getElementById(p+'-sec');
    el.className = 'tl-sec '+col; el.textContent = d.phase_remaining+'s';
    document.getElementById(p+'-c').textContent = (vc[dir]||0)+' xe';
  });
  const total = Object.values(vc).reduce((a,b)=>a+b,0);
  const eff = Math.min(99,Math.max(15,total>0?Math.round(55+total/5):50));
  document.getElementById('main-cyc').textContent = '• '+total+' xe/chu kỳ';
  document.getElementById('main-eff').textContent = eff+'%';
  document.getElementById('main-eff').style.color = eff>=75?'var(--green)':eff>=55?'var(--yellow)':'var(--orange)';
  document.getElementById('main-dot').className = 'eff-dot'+(eff<60?' warn':'');
  const isCongest = total>40, sb = document.getElementById('main-sbadge');
  sb.className = 'sbadge '+(isCongest?'cong':'norm');
  sb.innerHTML = isCongest?'&#9651; Ùn tắc':'&#10003; Bình thường';
}
async function poll() {
  try {
    const d = await fetch('/status').then(r=>r.json());
    updateMain(d);
    document.getElementById('vprog').style.width = d.progress+'%';
    document.getElementById('vmsg').textContent = d.message;
    const ok = d.model_ready;
    document.getElementById('mdot').className = 'mdot '+(ok?'ok':'warn');
    document.getElementById('mst').textContent = ok?'Model sẵn sàng':'Model đang tải...';
  } catch(e) {}
}
setInterval(poll,1000); poll();

async function uploadVideo() {
  const f = document.getElementById('vfile').files[0];
  if (!f) { document.getElementById('umsg').textContent='Chọn file trước'; return; }
  const fd = new FormData(); fd.append('file',f);
  document.getElementById('umsg').textContent='Đang tải lên...';
  try {
    const d = await fetch('/upload',{method:'POST',body:fd}).then(r=>r.json());
    document.getElementById('umsg').textContent = d.detail||d.message||'OK';
  } catch { document.getElementById('umsg').textContent='Lỗi kết nối'; }
}

async function simulate() {
  const counts={north:+document.getElementById('sn').value,south:+document.getElementById('ss').value,east:+document.getElementById('se').value,west:+document.getElementById('sw').value};
  try {
    const d = await fetch('/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({vehicle_counts:counts})}).then(r=>r.json());
    const rc = d.recommended_cycle;
    document.getElementById('smsg').textContent='Xanh → Bắc:'+rc.north+'s Nam:'+rc.south+'s Đông:'+rc.east+'s Tây:'+rc.west+'s';
  } catch { document.getElementById('smsg').textContent='Lỗi kết nối'; }
}

function genHours(n){const now=new Date();return Array.from({length:n},(_,i)=>{const d=new Date(now-(n-1-i)*3600000);return d.getHours().toString().padStart(2,'0')+':00';});}
function genData(n,base,noise){return Array.from({length:n},(_,i)=>{const p=i>=n-3?base*1.6:base;return Math.round(p+(Math.random()-.5)*noise*2);});}
const chartDefaults={responsive:true,maintainAspectRatio:false,interaction:{intersect:false,mode:'index'},plugins:{legend:{display:false},tooltip:{backgroundColor:'#1c2128',borderColor:'#30363d',borderWidth:1,titleColor:'#e6edf3',bodyColor:'#8b949e',padding:8}},scales:{x:{grid:{color:'#1c2128'},ticks:{color:'#6e7681',font:{size:9},maxTicksLimit:12}},y:{grid:{color:'#1c2128'},ticks:{color:'#6e7681',font:{size:9}},beginAtZero:true}}};
const COLORS=[{b:'#58a6ff',bg:'rgba(88,166,255,0.1)'},{b:'#3fb950',bg:'rgba(63,185,80,0.1)'},{b:'#d29922',bg:'rgba(210,153,34,0.1)'},{b:'#f0883e',bg:'rgba(240,136,62,0.1)'}];
const LABELS=['Đông','Bắc','Nam','Tây'];

let anaReady=false,areaChart,barChart,currentRange=12;
function buildAreaDatasets(n){return COLORS.map((c,i)=>({label:LABELS[i],data:genData(n,25+i*3,10),borderColor:c.b,backgroundColor:c.bg,fill:true,tension:.4,pointRadius:2,borderWidth:1.5}));}
function buildBarDatasets(){return COLORS.map((c,i)=>({label:LABELS[i],data:genData(6,25+i*3,10),backgroundColor:c.b+'55',borderColor:c.b,borderWidth:1}));}
function initAna(){
  areaChart=new Chart(document.getElementById('chartArea'),{type:'line',data:{labels:genHours(12),datasets:buildAreaDatasets(12)},options:chartDefaults});
  barChart=new Chart(document.getElementById('chartBar'),{type:'bar',data:{labels:genHours(6),datasets:buildBarDatasets()},options:chartDefaults});
  anaReady=true;
}
function setRange(h,el){
  document.querySelectorAll('.tbtn').forEach(b=>b.classList.remove('active'));
  el.classList.add('active'); currentRange=h;
  document.getElementById('area-sub').textContent='Xu hướng theo giờ – '+h+'h';
  if(areaChart){areaChart.data.labels=genHours(h);areaChart.data.datasets=buildAreaDatasets(h);areaChart.update();}
}
</script>
</body>
</html>"""


# ─── FastAPI app ──────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=load_model,     daemon=True).start()
    threading.Thread(target=countdown_loop, daemon=True).start()
    yield


app = FastAPI(title="SmartTraffic AI Server", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD_HTML


@app.get("/stream")
async def video_stream():
    """MJPEG stream — hiển thị bằng <img src='/stream'>."""
    placeholder = _placeholder_jpg()

    async def generate():
        while True:
            jpg = stream_frame_jpg  # CPython GIL đảm bảo đọc reference là atomic
            if jpg is None:
                jpg = placeholder
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
            await asyncio.sleep(0.04)  # ~25 fps

    return StreamingResponse(generate(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/status")
def status():
    with traffic_state_lock:
        phase        = PHASE_ORDER[traffic_state["phase_idx"]]
        phase_state  = traffic_state["phase_state"]
        remaining    = traffic_state["phase_remaining"]
        v_counts     = dict(traffic_state["vehicle_counts"])
        light_states = _build_light_states(phase, phase_state)
    with processing_lock:
        proc = dict(processing_status)
    return {
        "model_ready":     model is not None,
        "current_phase":   phase,
        "phase_state":     phase_state,
        "phase_remaining": remaining,
        "light_states":    light_states,
        "vehicle_counts":  v_counts,
        **proc,
    }


@app.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "Model chưa tải xong, thử lại sau vài giây")
    with processing_lock:
        is_running = processing_status["running"]
    if is_running:
        raise HTTPException(409, "Đang xử lý video khác, chờ xong rồi upload tiếp")

    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        raise HTTPException(400, "Chỉ chấp nhận .mp4 .avi .mov .mkv .webm")

    save_path = UPLOAD_DIR / f"{int(time.time())}{ext}"
    save_path.write_bytes(await file.read())

    threading.Thread(target=process_video, args=(str(save_path),), daemon=True).start()
    return {"ok": True, "message": "Bắt đầu xử lý", "file": save_path.name}


class SimulateRequest(BaseModel):
    vehicle_counts: dict[str, int]


@app.post("/simulate")
def simulate(req: SimulateRequest):
    """Nhập số xe thủ công để test không cần video."""
    recommended = {d: calc_green(req.vehicle_counts.get(d, 0)) for d in ROIS}
    with traffic_state_lock:
        traffic_state["vehicle_counts"]    = dict(req.vehicle_counts)
        traffic_state["recommended_cycle"] = recommended
    return {"ok": True, "recommended_cycle": recommended}


if __name__ == "__main__":
    print("=" * 50)
    print("  SmartTraffic AI Server")
    print("  Dashboard : http://localhost:8000")
    print("  API docs  : http://localhost:8000/docs")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8000)

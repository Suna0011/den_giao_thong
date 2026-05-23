# SmartTraffic — CLAUDE.md

## Tổng quan

Hệ thống đèn giao thông thông minh: YOLOv8 đếm xe từ video → tính giờ xanh theo lưu lượng → ESP32 bật GPIO điều khiển đèn thật.

## Cấu trúc

```
dengiaothong/
├── start.bat                        # Khởi động server (double-click)
├── ai/
│   ├── server.py                    # FastAPI server chính — ĐIỂM VÀO DUY NHẤT
│   ├── roi_setup.py                 # GUI vẽ ROI bằng chuột, chạy 1 lần
│   ├── roi_config.json              # Tọa độ ROI (tự sinh bởi roi_setup.py)
│   ├── yolov8n.pt                   # Model YOLO (có sẵn, không sửa)
│   ├── requirements.txt
│   └── uploads/                     # Video đã upload (tự sinh)
└── esp32/
    └── traffic_light/
        └── traffic_light.ino        # Firmware Arduino cho ESP32
```

## Chạy project

```bash
# 1. Cài thư viện (1 lần)
cd ai && pip install -r requirements.txt

# 2. Vẽ ROI cho video (1 lần) — bỏ qua nếu dùng ROI mặc định
python roi_setup.py --source ../traffic.mp4

# 3. Khởi động server
python server.py          # hoặc double-click start.bat
```

Dashboard: `http://localhost:8000`  
API docs: `http://localhost:8000/docs`

## API endpoints

| Method | Path | Mô tả |
|--------|------|--------|
| GET | `/` | Dashboard web |
| GET | `/status` | Trạng thái đèn + số xe (ESP32 poll mỗi 1s) |
| GET | `/stream` | MJPEG stream video nhận diện (~25fps) |
| POST | `/upload` | Upload video để AI phân tích |
| POST | `/simulate` | Nhập số xe thủ công để test |

## Logic cốt lõi

**Tính giờ xanh** (`calc_green` trong server.py):
```
giờ_xanh = clamp(20 + xe × 0.9, min=15, max=60)
```

**Chu kỳ pha** — 2 pha luân phiên:
- Pha 1: Bắc + Nam XANH → VÀNG 3s
- Pha 2: Đông + Tây XANH → VÀNG 3s

Giờ xanh pha tiếp theo được tính trước tại `t+4s` vào pha hiện tại (`NEXT_PHASE_CALC_DELAY`).

**Đếm xe từ video** (`process_video`):
- Xử lý mỗi 2 frame (frame skip)
- Confidence threshold: 0.2
- Dùng rolling window 20 frame để lấy trung bình số xe
- Cập nhật `traffic_state` mỗi 10 frame đã xử lý

**MJPEG stream** (`/stream`):
- Frame được annotate (ROI, bounding box, nhãn) lưu vào `stream_frame_jpg` (global, dùng `stream_lock`)
- Khi chưa có video: hiện placeholder đen
- `process_video` phải khai báo `global stream_frame_jpg` để ghi vào đúng biến

## Hằng số quan trọng (server.py)

```python
MIN_GREEN             = 15   # giây xanh tối thiểu
MAX_GREEN             = 60   # giây xanh tối đa
YELLOW_DURATION       = 3    # giây vàng cố định
NEXT_PHASE_CALC_DELAY = 4    # giây tính trước pha tiếp
WINDOW                = 20   # rolling window đếm xe
```

## ROI mặc định

```python
"north": (0.3, 0.0, 0.7, 0.45)   # dải giữa, nửa trên
"south": (0.3, 0.55, 0.7, 1.0)   # dải giữa, nửa dưới
"east":  (0.55, 0.3, 1.0, 0.7)   # bên phải, dải giữa
"west":  (0.0, 0.3, 0.45, 0.7)   # bên trái, dải giữa
```
Tọa độ là tỉ lệ `(x1, y1, x2, y2)` so với kích thước frame. Ghi đè bằng `roi_config.json`.

## GPIO ESP32

| Hướng | R | Y | G |
|-------|---|---|---|
| North | 16 | 17 | 18 |
| South | 19 | 21 | 22 |
| East | 25 | 26 | 27 |
| West | 32 | 33 | 23 |

Trước khi upload firmware, sửa 3 dòng trong `traffic_light.ino`:
```cpp
const char* WIFI_SSID     = "TEN_WIFI";
const char* WIFI_PASSWORD = "MAT_KHAU_WIFI";
const char* SERVER_URL    = "http://<IP_MAY_TINH>:8000/status";
```

## Thread model

| Thread | Vai trò |
|--------|---------|
| main (uvicorn) | Xử lý HTTP request |
| `load_model` | Tải YOLOv8 khi startup |
| `countdown_loop` | Đếm ngược pha đèn, tick 1s |
| `process_video` | Chạy khi có video upload |

Các biến chia sẻ giữa thread đều có lock riêng:
- `traffic_state_lock` → `traffic_state`
- `processing_lock` → `processing_status`
- `stream_lock` → `stream_frame_jpg`

## Test không cần phần cứng

```bash
# Mô phỏng số xe
curl -X POST http://localhost:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{"vehicle_counts": {"north":10,"south":3,"east":7,"west":1}}'

# Upload video
curl -X POST http://localhost:8000/upload -F "file=@traffic.mp4"
```

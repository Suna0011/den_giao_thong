<h2 align="center">
    <a href="https://dainam.edu.vn/vi/khoa-cong-nghe-thong-tin">
    🎓 Faculty of Information Technology (DaiNam University)
    </a>
</h2>
 
<h2 align="center">
    ĐÈN GIAO THÔNG THÔNG MINH
</h2>

<div align="center">
    <p align="center">
        <img alt="AIoTLab Logo" width="170" src="https://github.com/user-attachments/assets/711a2cd8-7eb4-4dae-9d90-12c0a0a208a2" />
        <img alt="AIoTLab Logo" width="180" src="https://github.com/user-attachments/assets/dc2ef2b8-9a70-4cfa-9b4b-f6c2f25f1660" />
        <img alt="DaiNam University Logo" width="200" src="https://github.com/user-attachments/assets/77fe0fd1-2e55-4032-be3c-b1a705a1b574" />
    </p>

[![AIoTLab](https://img.shields.io/badge/AIoTLab-green?style=for-the-badge)](https://www.facebook.com/DNUAIoTLab)
[![Faculty of Information Technology](https://img.shields.io/badge/Faculty%20of%20Information%20Technology-blue?style=for-the-badge)](https://dainam.edu.vn/vi/khoa-cong-nghe-thong-tin)
[![DaiNam University](https://img.shields.io/badge/DaiNam%20University-orange?style=for-the-badge)](https://dainam.edu.vn)

</div>

---


Hệ thống điều khiển đèn giao thông thông minh sử dụng YOLOv8 để đếm xe từ video thực tế, tự động tính toán thời gian đèn xanh theo lưu lượng, và điều khiển đèn LED thật qua ESP32.

## Tính năng

- Nhận diện và đếm xe theo 4 hướng (Bắc, Nam, Đông, Tây) bằng YOLOv8
- Tự động tính thời gian đèn xanh theo lưu lượng xe thực tế
- MJPEG stream xem nhận diện trực tiếp trên trình duyệt
- Dashboard web theo dõi trạng thái đèn, số xe theo thời gian thực
- Điều khiển đèn LED thật qua ESP32 qua WiFi
- Hỗ trợ mô phỏng số xe để test không cần phần cứng

## Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| AI nhận diện | YOLOv8n (Ultralytics) |
| Backend server | FastAPI + Uvicorn |
| Xử lý video | OpenCV |
| Vi điều khiển | ESP32 (Arduino) |
| Giao tiếp | HTTP REST API |

---

## Yêu cầu

### Phần mềm
- Python 3.10 trở lên
- Arduino IDE (nếu dùng ESP32)

### Phần cứng (tuỳ chọn)
- ESP32 Dev Module
- 4 module đèn giao thông LED (chân: GND, R, Y, G)
- Breadboard + dây jumper

---

## Cài đặt

```bash
# 1. Clone repo
git clone <repo-url>
cd dengiaothong

# 2. Cài thư viện Python
cd ai
pip install -r requirements.txt
```

---

## Cách chạy

### Bước 1 — Vẽ vùng quan sát ROI (tuỳ chọn, 1 lần duy nhất)

Nếu muốn tùy chỉnh vùng quan sát cho video của bạn:

```bash
cd ai
python roi_setup.py --source ../traffic.mp4
```

Dùng chuột vẽ hình chữ nhật cho từng hướng, nhấn **SPACE** để chuyển hướng, **Q** để lưu.

> Bỏ qua bước này nếu dùng ROI mặc định (xem bên dưới).

### Bước 2 — Khởi động server

**Cách đơn giản:** Double-click file `start.bat`

**Hoặc chạy bằng terminal:**

```bash
cd ai
python server.py
```

Sau khi khởi động:
- **Dashboard:** http://localhost:8000
- **API docs:** http://localhost:8000/docs

### Bước 3 — Upload video để phân tích

Vào Dashboard tại http://localhost:8000, chọn file video và nhấn **Tải lên & Phân tích**.

Hoặc dùng lệnh:

```bash
curl -X POST http://localhost:8000/upload -F "file=@traffic.mp4"
```

### Dừng server

Nhấn **Ctrl + C** trong terminal.

---

## API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|--------|
| GET | `/` | Dashboard web |
| GET | `/status` | Trạng thái đèn + số xe (ESP32 poll mỗi 1s) |
| GET | `/stream` | MJPEG stream video nhận diện (~25 fps) |
| POST | `/upload` | Upload video để AI phân tích |
| POST | `/simulate` | Nhập số xe thủ công để test |

---

## Test không cần phần cứng

Mô phỏng số xe để kiểm tra logic đèn:

```bash
curl -X POST http://localhost:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{"vehicle_counts": {"north":10,"south":3,"east":7,"west":1}}'
```

---

## Cấu hình ESP32

### Sơ đồ nối dây

| Hướng | R | Y | G |
|-------|---|---|---|
| North | 16 | 17 | 18 |
| South | 19 | 21 | 22 |
| East | 25 | 26 | 27 |
| West | 32 | 33 | 23 |

> GND của 4 module nối chung vào GND của ESP32.

### Nạp firmware

1. Mở `esp32/traffic_light/traffic_light.ino` bằng Arduino IDE
2. Sửa 3 dòng sau:

```cpp
const char* WIFI_SSID     = "TEN_WIFI";
const char* WIFI_PASSWORD = "MAT_KHAU_WIFI";
const char* SERVER_URL    = "http://<IP_MAY_TINH>:8000/status";
```

> Lấy IP máy tính: mở `cmd` → gõ `ipconfig` → lấy **IPv4 Address**

3. `Tools → Board → ESP32 Dev Module`
4. Chọn đúng COM Port → nhấn **Upload**

ESP32 sẽ tự động poll `/status` mỗi 1 giây và bật GPIO tương ứng.

---

## Logic hoạt động

```
Video → YOLOv8 đếm xe 4 hướng → tính thời gian đèn xanh
→ Pha 1: Bắc + Nam XANH, Đông + Tây ĐỎ → VÀNG 3s
→ Pha 2: Đông + Tây XANH, Bắc + Nam ĐỎ → VÀNG 3s → lặp lại
```

**Công thức tính giờ xanh:**

```
giờ_xanh = clamp(20 + số_xe × 0.9, min=15s, max=60s)
```

Pha nào có nhiều xe hơn → đèn xanh lâu hơn.

---

## ROI mặc định

Khi chưa có `roi_config.json`, hệ thống dùng vùng quan sát mặc định:

| Hướng | Vùng (x1, y1, x2, y2) | Mô tả |
|-------|------------------------|--------|
| North | (0.3, 0.0, 0.7, 0.45) | Dải giữa, nửa trên |
| South | (0.3, 0.55, 0.7, 1.0) | Dải giữa, nửa dưới |
| East | (0.55, 0.3, 1.0, 0.7) | Bên phải, dải giữa |
| West | (0.0, 0.3, 0.45, 0.7) | Bên trái, dải giữa |

Tọa độ là tỉ lệ so với kích thước frame (0.0 → 1.0).

---

## Cấu trúc thư mục

```
dengiaothong/
├── start.bat                        # Khởi động server (double-click)
├── traffic.mp4                      # Video mẫu
├── ai/
│   ├── server.py                    # FastAPI server chính
│   ├── roi_setup.py                 # GUI vẽ ROI bằng chuột
│   ├── roi_config.json              # Tọa độ ROI (tự sinh bởi roi_setup.py)
│   ├── yolov8n.pt                   # Model YOLO
│   ├── requirements.txt
│   └── uploads/                     # Video đã upload
└── esp32/
    └── traffic_light/
        └── traffic_light.ino        # Firmware Arduino cho ESP32
```

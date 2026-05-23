"""
Công cụ vẽ ROI (vùng quan sát) thủ công cho từng hướng đường.
Chạy: python roi_setup.py --source video.mp4
Kết quả lưu vào roi_config.json để detector.py đọc.
"""

import cv2
import json
import argparse

DIRECTIONS = ["north", "south", "east", "west"]
DIR_COLORS = {
    "north": (0, 255, 0),
    "south": (255, 80, 0),
    "east":  (0, 80, 255),
    "west":  (255, 0, 220),
}

rois = {}
drawing = False
start = (0, 0)
current_dir_idx = 0
temp_rect = None


def mouse_cb(event, x, y, flags, param):
    global drawing, start, temp_rect
    frame_ref, w, h = param
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        temp_rect = (start, (x, y))
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        direction = DIRECTIONS[current_dir_idx]
        rois[direction] = (start[0]/w, start[1]/h, x/w, y/h)
        temp_rect = None
        print(f"  ✓ {direction}: ({start[0]/w:.2f}, {start[1]/h:.2f}, {x/w:.2f}, {y/h:.2f})")


def main():
    global current_dir_idx

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0")
    parser.add_argument("--output", default="roi_config.json")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    ret, frame = cap.read()
    if not ret:
        print("Không đọc được frame từ nguồn.")
        return
    cap.release()

    h, w = frame.shape[:2]
    print("\n=== Cấu hình ROI vùng quan sát ===")
    print("Vẽ hình chữ nhật cho từng hướng bằng chuột trái.")
    print("Nhấn SPACE để chuyển hướng tiếp theo, Q để lưu và thoát.\n")

    cv2.namedWindow("ROI Setup")
    cv2.setMouseCallback("ROI Setup", mouse_cb, (frame, w, h))

    while current_dir_idx < len(DIRECTIONS):
        direction = DIRECTIONS[current_dir_idx]
        display = frame.copy()

        # Vẽ ROI đã chọn
        for d, roi in rois.items():
            x1, y1, x2, y2 = int(roi[0]*w), int(roi[1]*h), int(roi[2]*w), int(roi[3]*h)
            cv2.rectangle(display, (x1, y1), (x2, y2), DIR_COLORS[d], 2)
            cv2.putText(display, d, (x1+4, y1+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, DIR_COLORS[d], 2)

        # ROI đang vẽ
        if temp_rect:
            cv2.rectangle(display, temp_rect[0], temp_rect[1], DIR_COLORS[direction], 1)

        cv2.putText(display, f"Ve ROI cho huong: {direction.upper()} (SPACE = xong)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, DIR_COLORS[direction], 2)

        cv2.imshow("ROI Setup", display)
        key = cv2.waitKey(30) & 0xFF
        if key == ord(" ") and direction in rois:
            current_dir_idx += 1
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(rois, f, indent=2)
    print(f"\nĐã lưu cấu hình ROI vào {args.output}")
    print(json.dumps(rois, indent=2))


if __name__ == "__main__":
    main()

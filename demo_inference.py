import os
import glob
import random
import cv2
import numpy as np
import math
import matplotlib.pyplot as plt
from ultralytics import YOLO
import logging
import sys

# --- 1. CẤU HÌNH ---
# (Các thông số bạn đã tinh chỉnh)

# --- Đường dẫn ---
MODEL_PATH = os.path.join('runs', 'detect', 'traffic_sign_exp2', 'weights', 'best.pt')
TEST_IMAGE_DIR = os.path.join('data', 'test', 'images')

# --- Cài đặt Demo ---
DEMO_IMG_SIZE = 640
COLS = 3 # 3 ảnh mỗi hàng

# --- Cài đặt Trực quan (Theo yêu cầu của bạn) ---
BOX_COLOR = (0, 255, 0)      # Xanh lá
TEXT_COLOR = (255, 255, 255) # Trắng
LABEL_BG_COLOR = (0, 0, 0)   # Đen
CONF_THRESHOLD = 0.50
ALPHA = 0.95
LABEL_PADDING = 6
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 1
BOX_THICKNESS = 9
TEXT_THICKNESS_DRAW = 1
TEXT_THICKNESS_CALC = 2

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# =======================================================================
# --- HÀM MAIN ---
# =======================================================================
def main():
    logging.info("--- Bắt đầu Demo Inference (VS Code) ---")
    
    # --- 1. Tải Model (Checklist) ---
    if not os.path.exists(MODEL_PATH):
        logging.error(f"LỖI: Không tìm thấy model tại {MODEL_PATH}")
        sys.exit(1)
    logging.info(f"Đang tải model từ: {MODEL_PATH}...")
    model = YOLO(MODEL_PATH)
    logging.info("✅ Tải model thành công!")

    # --- 2. Lấy Ảnh (Checklist - 3+ images) ---
    all_images = glob.glob(os.path.join(TEST_IMAGE_DIR, '*.png'))
    all_images.extend(glob.glob(os.path.join(TEST_IMAGE_DIR, '*.jpg')))
    
    if not all_images:
        logging.error(f"LỖI: Không tìm thấy ảnh nào trong {TEST_IMAGE_DIR}")
        logging.error("Bạn đã chạy 'prepare_test_set.py' chưa?")
        sys.exit(1)
    
    max_images = len(all_images)
    logging.info(f"Đã tìm thấy tổng cộng {max_images} ảnh test.")

    # --- (CẢI TIẾN) HỎI NGƯỜI DÙNG SỐ LƯỢNG ẢNH ---
    while True:
        try:
            # \n (xuống dòng) để câu hỏi dễ đọc hơn
            user_input = input(f"\nBạn muốn demo bao nhiêu ảnh (tối đa {max_images})? ")
            num_to_get = int(user_input)
            
            if 0 < num_to_get <= max_images:
                break # Thoát vòng lặp nếu số hợp lệ
            else:
                logging.warning(f"Lỗi: Vui lòng nhập một số từ 1 đến {max_images}.")
        except ValueError:
            logging.warning("Lỗi: Vui lòng chỉ nhập số (ví dụ: 3, 6).")
    
    # Lấy đúng số lượng ảnh mà người dùng yêu cầu
    sample_image_paths = random.sample(all_images, num_to_get)
    logging.info(f"Đã chọn {len(sample_image_paths)} ảnh ngẫu nhiên để demo...")

    # --- 3. Chạy Dự đoán & Trực quan hóa (Checklist) ---
    NUM_CLASSES = 43
    class_names = [f"Class {i}" for i in range(NUM_CLASSES)]
    
    NUM_SAMPLES = len(sample_image_paths)
    ROWS = math.ceil(NUM_SAMPLES / COLS)
    
    plt.figure(figsize=(10 * COLS, 8 * ROWS))
    plt.suptitle("Kết quả Demo Inference", fontsize=24, y=0.98)

    results = model.predict(sample_image_paths, conf=CONF_THRESHOLD)

    for i, res in enumerate(results):
        # 1. Tải ảnh GỐC và PHÓNG TO
        img_low_res = cv2.imread(res.path)
        h_orig, w_orig = img_low_res.shape[:2]
        img_high_res = cv2.resize(img_low_res, (DEMO_IMG_SIZE, DEMO_IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        overlay = img_high_res.copy()
        
        w_scale = DEMO_IMG_SIZE / w_orig
        h_scale = DEMO_IMG_SIZE / h_orig

        # Vòng lặp 1: Vẽ TẤT CẢ các nền nhãn (trong suốt)
        for box in res.boxes:
            x1_orig, y1_orig, _, _ = [int(coord) for coord in box.xyxy[0]]
            x1 = int(x1_orig * w_scale)
            y1 = int(y1_orig * h_scale)
            
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = f"{class_names[cls_id]} ({conf:.2f})"
            
            (text_width, text_height), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, TEXT_THICKNESS_CALC)
            
            bg_x1 = x1
            bg_y1 = y1 - text_height - baseline - LABEL_PADDING
            bg_x2 = x1 + text_width + (LABEL_PADDING * 2)
            bg_y2 = y1 - baseline + LABEL_PADDING

            if bg_y1 < 0:
                bg_y1 = y1 + baseline - LABEL_PADDING
                bg_y2 = y1 + text_height + baseline + LABEL_PADDING
            
            cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), LABEL_BG_COLOR, -1)

        # 7. TRỘN ẢNH
        img_high_res = cv2.addWeighted(overlay, ALPHA, img_high_res, 1 - ALPHA, 0)
        
        # Vòng lặp 2: Vẽ VIỀN RẮN (solid) và CHỮ (text)
        for box in res.boxes:
            x1_orig, y1_orig, x2_orig, y2_orig = [int(coord) for coord in box.xyxy[0]]
            x1 = int(x1_orig * w_scale)
            y1 = int(y1_orig * h_scale)
            x2 = int(x2_orig * w_scale)
            y2 = int(y2_orig * h_scale)
            
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = f"{class_names[cls_id]} ({conf:.2f})"
            (text_width, text_height), baseline = cv2.getTextSize(label, FONT, FONT_SCALE, TEXT_THICKNESS_CALC)
            
            cv2.rectangle(img_high_res, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)
            
            text_y = y1 - baseline - LABEL_PADDING
            if (y1 - text_height - baseline - LABEL_PADDING) < 0:
                text_y = y1 + text_height + baseline
            text_x = x1 + LABEL_PADDING
            
            cv2.putText(img_high_res, label, (text_x, text_y), FONT, FONT_SCALE, TEXT_COLOR, TEXT_THICKNESS_DRAW, cv2.LINE_AA)

        # 11. Hiển thị ảnh
        img_rgb = cv2.cvtColor(img_high_res, cv2.COLOR_BGR2RGB)
        ax = plt.subplot(ROWS, COLS, i + 1)
        ax.imshow(img_rgb)
        ax.set_title(f"Kết quả cho: {os.path.basename(res.path)}")
        ax.axis('off')

    # --- DÒNG ĐÃ THAY ĐỔI ---
    # Thêm 'h_pad=4.0' để tăng khoảng cách dọc giữa các hàng ảnh
    plt.tight_layout(rect=[0, 0.03, 1, 0.95], h_pad=4.0) 
    
    logging.info("Đang hiển thị cửa sổ kết quả Matplotlib...")
    plt.show()

if __name__ == "__main__":
    main()
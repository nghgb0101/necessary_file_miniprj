import os
import glob
from ultralytics import YOLO
import logging

# --- Cấu hình ---
# Đường dẫn đến model 'best.pt' bạn vừa huấn luyện
MODEL_PATH = os.path.join('runs', 'detect', 'traffic_sign_exp1', 'weights', 'best.pt')

# Thư mục chứa ảnh test (đã chuẩn bị ở Task D1-A2)
TEST_IMAGE_DIR = os.path.join('data', 'test')

# Số lượng ảnh muốn test
NUM_SAMPLES = 10

# Nơi lưu kết quả dự đoán (ảnh đã được vẽ)
OUTPUT_DIR_NAME = 'test_inference_samples' 
# (Kết quả sẽ nằm trong 'runs/detect/test_inference_samples/')

# Ngưỡng tin cậy tối thiểu để hiển thị (theo checklist của bạn)
CONF_THRESHOLD_CHECK = 0.8

# --- Thiết lập Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    logging.info(f"--- Bắt đầu Task D1-A4: Chạy Inference trên {NUM_SAMPLES} ảnh mẫu ---")

    # 1. Kiểm tra model
    if not os.path.exists(MODEL_PATH):
        logging.error(f"Lỗi: Không tìm thấy model tại: {MODEL_PATH}")
        logging.error("Bạn đã chạy Task D1-A1 (Huấn luyện) chưa?")
        return
    
    # 2. Lấy danh sách ảnh test
    # Tìm tất cả các file ảnh (.png, .jpg, .bmp)
    image_paths = glob.glob(os.path.join(TEST_IMAGE_DIR, '*.png'))
    image_paths.extend(glob.glob(os.path.join(TEST_IMAGE_DIR, '*.jpg')))
    image_paths.extend(glob.glob(os.path.join(TEST_IMAGE_DIR, '*.bmp')))
    
    if not image_paths:
        logging.error(f"Lỗi: Không tìm thấy ảnh nào trong: {TEST_IMAGE_DIR}")
        logging.error("Bạn đã chạy Task D1-A2 (Prepare Test Set) chưa?")
        return
        
    # Lấy 10 ảnh đầu tiên
    sample_images = image_paths[:NUM_SAMPLES]
    logging.info(f"Đã tìm thấy {len(image_paths)} ảnh, sẽ chạy dự đoán trên {len(sample_images)} ảnh.")

    # 3. Tải model
    try:
        model = YOLO(MODEL_PATH)
        logging.info("Tải model thành công.")
    except Exception as e:
        logging.error(f"Lỗi khi tải model: {e}")
        return

    # 4. Chạy dự đoán
    logging.info("Đang chạy dự đoán...")
    try:
        results = model.predict(
            source=sample_images,   # Danh sách 10 ảnh
            save=True,              # RẤT QUAN TRỌNG: Lưu ảnh kết quả
            project='runs/detect',  # Thư mục gốc để lưu
            name=OUTPUT_DIR_NAME,   # Tên thư mục con
            exist_ok=True           # Không báo lỗi nếu thư mục đã tồn tại
        )
        
        logging.info(f"Đã lưu ảnh kết quả vào thư mục: runs/detect/{OUTPUT_DIR_NAME}")

        # 5. In kết quả ra Terminal (Checklist)
        print("\n--- KẾT QUẢ DỰ ĐOÁN (Confidence > 0) ---")
        
        for res in results:
            img_name = os.path.basename(res.path)
            print(f"\n--- Ảnh: {img_name} ---")
            
            if len(res.boxes) == 0:
                print("  (Không phát hiện thấy biển báo nào)")
                continue

            for box in res.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                # Kiểm tra checklist
                check_conf = "Yes" if confidence > CONF_THRESHOLD_CHECK else "No"
                
                # In ra theo format: [Class] [Confidence] [Checklist >0.8]
                print(f"  > Class: {class_id:<5} Confidence: {confidence:.4f}   (☐ Confidence >0.8: {check_conf})")
        
        logging.info("\n--- HOÀN THÀNH ---")
        logging.info("Hãy mở thư mục 'runs/detect/test_inference_samples' để xem kết quả bằng mắt.")

    except Exception as e:
        logging.error(f"Lỗi trong quá trình dự đoán: {e}")

if __name__ == "__main__":
    main()

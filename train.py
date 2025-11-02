import os
from ultralytics import YOLO
import logging

# Thiết lập logging để dễ theo dõi
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    logging.info("--- Bắt đầu Task D1-A1: Huấn luyện Model Detection (Run 1) ---")

    try:
        # 1. Tải model YOLOv8n (bản detection)
        # Dùng 'yolov8n.pt' (cho detection)
        model = YOLO('yolov8n.pt')

        # 2. Tìm đường dẫn tuyệt đối đến file 'data.yaml'
        # Code này đi từ 'scripts/train.py' -> 'scripts/' -> 'traffic-sign-project/'
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        config_path = os.path.join(project_root, 'data.yaml')

        if not os.path.exists(config_path):
            logging.error(f"Lỗi: Không tìm thấy file 'data.yaml' tại {config_path}")
            return

        logging.info(f"Sử dụng file cấu hình: {config_path}")

        # 3. Bắt đầu huấn luyện với các tham số từ Plan
        logging.info("Bắt đầu huấn luyện. Quá trình này có thể mất thời gian...")
        model.train(
            task='detect',        # Chỉ định rõ task là 'detect'
            data=config_path,     # Đường dẫn file config
            epochs=20,            # Số epochs từ plan
            imgsz=64,             # Kích thước ảnh
            batch=32,             # Batch size
            name='traffic_sign_exp1'  # Tên thư mục lưu kết quả
        )

        logging.info("--- HUẤN LUYỆN HOÀN TẤT ---")
        logging.info(f"Kết quả được lưu tại: {os.path.join(project_root, 'runs', 'detect', 'traffic_sign_exp1')}")

    except Exception as e:
        logging.error(f"Huấn luyện thất bại: {e}")

if __name__ == '__main__':
    main()
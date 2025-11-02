import os
from ultralytics import YOLO
import logging
import torch
import sys

# Thiết lập logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    logging.info("--- Bắt đầu Task: Huấn luyện Model Detection (Run 2) ---")

    # 1. KIỂM TRA GPU (Bắt buộc)
    if not torch.cuda.is_available():
        logging.error("❌ LỖI: Không tìm thấy GPU (CUDA)!")
        logging.error("Đã dừng script. Vui lòng kiểm tra cài đặt CUDA và PyTorch.")
        sys.exit(1) # Dừng lại với mã lỗi
        
    logging.info(f"✅ GPU (CUDA) đã được phát hiện: {torch.cuda.get_device_name(0)}")

    try:
        # 2. Tải model YOLOv8n (bản detection)
        model = YOLO('yolov8n.pt')

        # 3. Tìm đường dẫn file config 'data.yaml'
        try:
            # Giả định script này nằm trong thư mục 'scripts/'
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        except NameError:
            # Nếu chạy tương tác (ví dụ: notebook)
            project_root = os.path.dirname(os.getcwd())
            
        config_path = os.path.join(project_root, 'data.yaml')

        if not os.path.exists(config_path):
            logging.error(f"Lỗi: Không tìm thấy file 'data.yaml' tại {config_path}")
            return

        logging.info(f"Sử dụng file cấu hình: {config_path}")

        # 4. Bắt đầu huấn luyện (Run 2) với các tham số mới
        logging.info(f"Bắt đầu huấn luyện: epochs=50, imgsz=128")
        
        # Cảnh báo về kích thước ảnh
        if 128 <= 64:
             logging.warning("Cảnh báo: imgsz=128 vẫn rất nhỏ. Kết quả có thể không cải thiện nhiều.")

        model.train(
            task='detect',        # <-- Đảm bảo là 'detect'
            data=config_path,
            
            # --- Tham số từ yêu cầu của bạn cho Run 2 ---
            epochs=50,            # Số epochs mới
            imgsz=128,            # Kích thước ảnh mới
            
            # --- Các tham số khác ---
            batch=32,             # Giữ nguyên batch size (hoặc 16 nếu VRAM 4060 không đủ)
            name='traffic_sign_exp2', # Tên thư mục lưu kết quả mới
            patience=10,          # Dừng sớm nếu mAP50-95 không cải thiện
            optimizer='AdamW'
        )

        logging.info("--- HUẤN LUYỆN (Run 2) HOÀN TẤT ---")
        
        # Đường dẫn đầu ra ĐÚNG cho bài toán detection
        output_path = os.path.join(project_root, 'runs', 'detect', 'traffic_sign_exp2')
        logging.info(f"Kết quả được lưu tại: {output_path}")
        logging.info(f"Model tốt nhất: {os.path.join(output_path, 'weights', 'best.pt')}")

    except Exception as e:
        logging.error(f"Huấn luyện thất bại: {e}")
        import traceback
        logging.error(traceback.format_exc())

if __name__ == '__main__':
    main()
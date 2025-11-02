import os
import subprocess
import sys
import logging

try:
    import kaggle
except ImportError:
    logging.error("Thư viện 'kaggle' chưa được cài đặt.")
    logging.info("Vui lòng chạy: pip install kaggle")
    sys.exit(1)

# --- Cấu hình ---
DATASET_SLUG = 'meowmeowmeowmeowmeow/gtsrb-german-traffic-sign'

# Dòng quan trọng đã thay đổi:
# 'data/' có nghĩa là tạo thư mục 'data' ngay tại nơi file script này đang chạy.
DESTINATION_FOLDER = 'data/' 

# --- Thiết lập logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def download_and_unzip_dataset():
    """
    Tải và giải nén dataset từ Kaggle API.
    """
    # 1. Tạo thư mục đích (nếu chưa có)
    os.makedirs(DESTINATION_FOLDER, exist_ok=True)
    logging.info(f"Thư mục '{DESTINATION_FOLDER}' đã sẵn sàng.")

    # 2. Xác thực và tải
    logging.info(f"Đang bắt đầu tải dataset: {DATASET_SLUG}...")
    try:
        kaggle.api.dataset_download_files(
            DATASET_SLUG,
            path=DESTINATION_FOLDER,
            unzip=True  # Tự động giải nén
        )
        logging.info(f"Đã tải và giải nén thành công vào: {DESTINATION_FOLDER}")

        # 3. Liệt kê các file đã giải nén
        logging.info(f"Các file và thư mục trong '{DESTINATION_FOLDER}':")
        for item in os.listdir(DESTINATION_FOLDER):
            print(f"  - {item}")

    except Exception as e:
        logging.error(f"Đã xảy ra lỗi trong quá trình tải hoặc giải nén: {e}")
        logging.warning("Vui lòng kiểm tra lại 'kaggle.json' và tên dataset.")

# --- Hàm chính để chạy ---
if __name__ == "__main__":
    download_and_unzip_dataset()
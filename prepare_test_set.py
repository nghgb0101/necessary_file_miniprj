import os
import pandas as pd
import shutil
from tqdm import tqdm
import logging

# --- Thiết lập Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 1. Định nghĩa các đường dẫn ---
DATA_DIR = 'data'

# Nguồn: Dùng file CSV và thư mục Test GỐC từ Kaggle
SOURCE_CSV = os.path.join(DATA_DIR, 'Test.csv')
# (Thư mục chứa ảnh Test gốc)
SOURCE_IMG_DIR_BASE = os.path.join(DATA_DIR) 

# Đích: Thư mục mới theo yêu cầu của plan
DEST_IMG_DIR = os.path.join(DATA_DIR, 'test', 'images')

def main():
    logging.info("--- Bắt đầu Task D1-A2: Chuẩn bị Test Set (từ thư mục gốc) ---")
    
    # 1. Kiểm tra file CSV nguồn
    if not os.path.exists(SOURCE_CSV):
        logging.error(f"Lỗi: Không tìm thấy file 'Test.csv' tại {SOURCE_CSV}")
        logging.warning("Script này được thiết kế để dùng Test set GỐC từ Kaggle.")
        return

    # 2. Tạo thư mục đích
    os.makedirs(DEST_IMG_DIR, exist_ok=True)
    logging.info(f"Đã tạo thư mục đích: {DEST_IMG_DIR}")

    # 3. Đọc file CSV để lấy danh sách ảnh
    try:
        df = pd.read_csv(SOURCE_CSV)
        logging.info(f"Tổng cộng có {df.shape[0]} ảnh test sẽ được sao chép.")
    except Exception as e:
        logging.error(f"Không thể đọc file {SOURCE_CSV}: {e}")
        return

    # 4. Sao chép file
    file_count = 0
    # Dùng tqdm để tạo thanh tiến trình
    for _, row in tqdm(df.iterrows(), total=df.shape[0], desc="Đang sao chép ảnh test"):
        try:
            # Cột 'Path' trong Test.csv có dạng 'Test/00000.png'
            img_path_relative = row['Path'] 
            # Nối 'data' với 'Test/00000.png'
            source_img_path = os.path.join(SOURCE_IMG_DIR_BASE, img_path_relative)
            
            if not os.path.exists(source_img_path):
                logging.warning(f"Bỏ qua: Không tìm thấy file {source_img_path}")
                continue
            
            # Tên file đích (ví dụ: '00000.png')
            img_basename = os.path.basename(source_img_path)
            dest_img_path = os.path.join(DEST_IMG_DIR, img_basename)
            
            # Sao chép
            shutil.copy(source_img_path, dest_img_path)
            file_count += 1
            
        except Exception as e:
            logging.error(f"Lỗi khi sao chép file {row['Path']}: {e}")

    logging.info("--- HOÀN THÀNH ---")
    logging.info(f"Đã sao chép thành công {file_count} / {df.shape[0]} ảnh.")
    logging.info(f"Thư mục Test Set đã sẵn sàng tại: {DEST_IMG_DIR}")
    logging.warning("Lưu ý: Thư mục này chỉ chứa ảnh (không có labels) và sẽ được dùng cho 'predict'.")

if __name__ == "__main__":
    main()
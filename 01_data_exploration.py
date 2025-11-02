import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import logging
import numpy as np

# --- Thiết lập Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 1. Định nghĩa các hằng số và đường dẫn ---

# Đường dẫn gốc chứa dữ liệu
DATA_DIR = 'data'
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'Train.csv')

# Đường dẫn đầu ra cho báo cáo
OUTPUT_DIR = 'reports'
CLASS_DIST_IMG_PATH = os.path.join(OUTPUT_DIR, 'class_distribution.png')
SAMPLE_IMG_PATH = os.path.join(OUTPUT_DIR, 'sample_images.png')

RANDOM_SEED = 42

# --- 2. Hàm phân tích phân phối Class ---
def analyze_class_distribution(df, output_path):
    """
    Đếm số lượng ảnh cho mỗi class và lưu biểu đồ bar chart.
    """
    logging.info("Đang phân tích phân phối class...")
    class_counts = df['ClassId'].value_counts().sort_index()
    
    plt.figure(figsize=(15, 7))
    class_counts.plot(kind='bar')
    plt.title(f'Phân phối số lượng ảnh theo Class (Tổng cộng {len(df)} ảnh)')
    plt.xlabel('ClassId')
    plt.ylabel('Số lượng ảnh')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    
    logging.info(f"Đã lưu biểu đồ phân phối class tại: {output_path}")

# --- 3. Hàm visualize ảnh mẫu (KHÔNG có Bounding Box) ---
def visualize_samples(df, data_dir, output_path, num_samples=25):
    """
    Lấy ngẫu nhiên 'num_samples' ảnh và lưu thành một ảnh grid 5x5.
    (Không vẽ bounding box)
    """
    logging.info("Đang tạo ảnh sample (không có bounding box)...")
    
    # Lấy N mẫu ngẫu nhiên
    sample_df = df.sample(num_samples, random_state=RANDOM_SEED)
    
    # Tạo một grid 5x5
    fig, axes = plt.subplots(5, 5, figsize=(15, 15))
    axes = axes.flatten() # Chuyển grid 2D thành mảng 1D để dễ lặp
    
    for i, (idx, row) in enumerate(sample_df.iterrows()):
        img_path = os.path.join(data_dir, row['Path'])
        ax = axes[i]
        
        try:
            # Mở ảnh bằng PIL
            with Image.open(img_path) as img:
                
                # *** ĐÃ LOẠI BỎ PHẦN VẼ BOUNDING BOX ***
                
                # Hiển thị ảnh gốc lên Matplotlib
                ax.imshow(img)
                ax.set_title(f"Class: {row['ClassId']}")
                ax.axis('off') # Ẩn các trục tọa độ
                
        except Exception as e:
            logging.warning(f"Không thể đọc ảnh {img_path}: {e}")
            ax.set_title(f"Lỗi đọc file")
            ax.axis('off')
            
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logging.info(f"Đã lưu ảnh sample tại: {output_path}")

# --- 4. Hàm Main để chạy script ---
def main():
    logging.info("--- Bắt đầu Task: Phân tích dữ liệu (Rút gọn) ---")
    
    # Tạo thư mục đầu ra nếu chưa có
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logging.info(f"Đã tạo/xác nhận thư mục đầu ra: {OUTPUT_DIR}")

    # --- Đọc dữ liệu ---
    logging.info(f"Đang đọc file {TRAIN_CSV_PATH}...")
    try:
        df = pd.read_csv(TRAIN_CSV_PATH)
    except FileNotFoundError:
        logging.error(f"Lỗi: Không tìm thấy file {TRAIN_CSV_PATH}. Vui lòng kiểm tra lại đường dẫn.")
        return
    logging.info(f"Tìm thấy tổng cộng {df.shape[0]} mẫu.")

    # --- 1. Phân tích Class ---
    analyze_class_distribution(df, CLASS_DIST_IMG_PATH)

    # --- 2. Visualize Samples ---
    visualize_samples(df, DATA_DIR, SAMPLE_IMG_PATH)

    logging.info("--- HOÀN THÀNH (Rút gọn) ---")
    logging.info(f"Bạn có thể tìm thấy các file kết quả tại: {OUTPUT_DIR}")

# Đảm bảo script chỉ chạy khi được gọi trực tiếp
if __name__ == "__main__":
    # Đảm bảo bạn đã cài đặt các thư viện cần thiết:
    # pip install pandas matplotlib pillow
    main()
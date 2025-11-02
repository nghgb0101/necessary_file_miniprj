import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import logging

# --- Thiết lập Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 1. Định nghĩa các hằng số và đường dẫn ---

# Đường dẫn gốc chứa dữ liệu (nơi có file Train.csv và thư mục Train/)
DATA_DIR = 'data'
TRAIN_CSV_PATH = os.path.join(DATA_DIR, 'Train.csv')

# Đường dẫn đầu ra cho dữ liệu đã xử lý
OUTPUT_DIR = os.path.join(DATA_DIR, 'yolo_dataset')

# Tỷ lệ phân chia train/val (85% train, 15% validation)
VAL_SIZE = 0.15
RANDOM_SEED = 42 # Để đảm bảo kết quả có thể tái lập

# --- 2. Hàm chuyển đổi tọa độ ---
def convert_to_yolo_format(img_width, img_height, roi_x1, roi_y1, roi_x2, roi_y2):
    """
    Chuyển đổi tọa độ Bounding Box (X1, Y1, X2, Y2) sang định dạng YOLO:
    (x_center_norm, y_center_norm, width_norm, height_norm)
    Tất cả các giá trị đều được chuẩn hóa (normalized) từ 0 đến 1.
    """
    # Tính toán chiều rộng và chiều cao của box
    box_width = roi_x2 - roi_x1
    box_height = roi_y2 - roi_y1
    
    # Tính toán tọa độ tâm của box
    center_x = roi_x1 + (box_width / 2)
    center_y = roi_y1 + (box_height / 2)
    
    # Chuẩn hóa các giá trị
    norm_x = center_x / img_width
    norm_y = center_y / img_height
    norm_w = box_width / img_width
    norm_h = box_height / img_height
    
    return norm_x, norm_y, norm_w, norm_h

# --- 3. Hàm xử lý chính cho mỗi dòng dữ liệu ---
def process_data(df, img_dest_dir, label_dest_dir):
    """
    Duyệt qua DataFrame, sao chép ảnh và tạo file label .txt tương ứng.
    """
    file_count = 0
    # Sử dụng tqdm để tạo thanh tiến trình
    for _, row in tqdm(df.iterrows(), total=df.shape[0]):
        try:
            class_id = row['ClassId']
            
            # Lấy đường dẫn ảnh nguồn
            # row['Path'] có dạng 'Train/00000.png'
            source_img_path = os.path.join(DATA_DIR, row['Path'])
            
            # Kiểm tra xem ảnh có tồn tại không
            if not os.path.exists(source_img_path):
                logging.warning(f"Bỏ qua: Không tìm thấy file ảnh {source_img_path}")
                continue
                
            # Tạo đường dẫn đích cho ảnh
            img_basename = os.path.basename(row['Path'])
            dest_img_path = os.path.join(img_dest_dir, img_basename)
            
            # Tạo đường dẫn đích cho label
            # Tên file label phải giống tên file ảnh, nhưng đuôi là .txt
            label_name = os.path.splitext(img_basename)[0] + '.txt'
            dest_label_path = os.path.join(label_dest_dir, label_name)
            
            # --- Tính toán YOLO ---
            img_width = row['Width']
            img_height = row['Height']
            
            yolo_coords = convert_to_yolo_format(
                img_width, img_height,
                row['Roi.X1'], row['Roi.Y1'],
                row['Roi.X2'], row['Roi.Y2']
            )
            
            # Tạo nội dung file label
            # Định dạng: <class_id> <x_center_norm> <y_center_norm> <width_norm> <height_norm>
            label_content = f"{class_id} {yolo_coords[0]:.6f} {yolo_coords[1]:.6f} {yolo_coords[2]:.6f} {yolo_coords[3]:.6f}\n"
            
            # --- Thực hiện sao chép và ghi file ---
            
            # 1. Sao chép file ảnh
            shutil.copy(source_img_path, dest_img_path)
            
            # 2. Ghi file label
            with open(dest_label_path, 'w') as f:
                f.write(label_content)
                
            file_count += 1
            
        except Exception as e:
            logging.error(f"Lỗi khi xử lý file {row['Path']}: {e}")
            
    return file_count

# --- 4. Hàm Main để chạy script ---
def main():
    logging.info("--- Bắt đầu Task D1-M4: Chuyển đổi dữ liệu sang định dạng YOLO ---")
    
    # --- Tạo các thư mục đầu ra ---
    logging.info("Đang tạo cấu trúc thư mục YOLO...")
    # Thư mục cho tập train
    train_img_dir = os.path.join(OUTPUT_DIR, 'train', 'images')
    train_label_dir = os.path.join(OUTPUT_DIR, 'train', 'labels')
    # Thư mục cho tập validation
    val_img_dir = os.path.join(OUTPUT_DIR, 'val', 'images')
    val_label_dir = os.path.join(OUTPUT_DIR, 'val', 'labels')
    
    # Tạo tất cả các thư mục (exist_ok=True để không báo lỗi nếu thư mục đã tồn tại)
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_label_dir, exist_ok=True)
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)

    # --- Đọc và Phân chia dữ liệu ---
    logging.info(f"Đang đọc file {TRAIN_CSV_PATH}...")
    df = pd.read_csv(TRAIN_CSV_PATH)
    logging.info(f"Tìm thấy tổng cộng {df.shape[0]} mẫu.")
    
    # Phân chia train/validation
    # Sử dụng 'stratify=df['ClassId']' là RẤT QUAN TRỌNG
    # Nó đảm bảo tỷ lệ các lớp trong tập train và val là như nhau
    # (Rất hữu ích vì dữ liệu của bạn bị mất cân bằng lớp)
    train_df, val_df = train_test_split(
        df,
        test_size=VAL_SIZE,
        random_state=RANDOM_SEED,
        stratify=df['ClassId']
    )
    logging.info(f"Đã chia dữ liệu: {train_df.shape[0]} mẫu train, {val_df.shape[0]} mẫu validation.")

    # --- Xử lý dữ liệu ---
    logging.info("Đang xử lý tập Train...")
    num_train = process_data(train_df, train_img_dir, train_label_dir)
    
    logging.info("Đang xử lý tập Validation...")
    num_val = process_data(val_df, val_img_dir, val_label_dir)

    logging.info("--- HOÀN THÀNH ---")
    logging.info(f"Đã xử lý thành công {num_train} file train (ảnh + label).")
    logging.info(f"Đã xử lý thành công {num_val} file validation (ảnh + label).")
    logging.info(f"Bạn có thể tìm thấy dữ liệu đã xử lý tại: {OUTPUT_DIR}")

# Đảm bảo script chỉ chạy khi được gọi trực tiếp
if __name__ == "__main__":
    main()
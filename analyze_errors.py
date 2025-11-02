import os
import glob
import logging
import pandas as pd
from PIL import Image

# --- Cấu hình ---
# Thư mục chứa KẾT QUẢ ẢNH từ Task D2-M1
EVAL_RESULTS_DIR = os.path.join('runs', 'detect', 'full_eval_results')

# Thư mục đích
REPORTS_DIR = 'reports'

# --- ĐÂY LÀ DÒNG ĐÃ SỬA ---
# Trỏ đến file CSV mà 'evaluate.py' đã thực sự TẠO RA
CSV_PATH = os.path.join(REPORTS_DIR, 'test_results.csv')
# -----------------------------

# Ảnh đầu ra mong muốn
OUTPUT_IMAGE_PATH = os.path.join(REPORTS_DIR, 'misclassified_examples.png')

# Số lượng ảnh (batch) để ghép vào grid
NUM_IMAGES_IN_GRID = 4
GRID_COLS = 2

# --- Thiết lập Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def analyze_metrics_csv():
    """
    Phân tích file test_results.csv để tìm các class yếu nhất.
    Đây chính là "error analysis notes".
    """
    logging.info(f"Đang phân tích metrics từ: {CSV_PATH}")
    
    try:
        df = pd.read_csv(CSV_PATH)
    except FileNotFoundError:
        logging.error(f"Lỗi: Không tìm thấy file {CSV_PATH}")
        logging.error("Bạn đã chạy 'evaluate.py' (Task D2-M1) chưa?")
        return
    except pd.errors.EmptyDataError:
        logging.error(f"Lỗi: File {CSV_PATH} bị rỗng (empty).")
        logging.error("Có vẻ 'evaluate.py' đã chạy nhưng không lưu được metrics.")
        return

    # Sắp xếp theo mAP50-95 (chỉ số tổng hợp)
    # Lấy các cột metrics (loại bỏ các cột không phải số)
    metric_cols = [col for col in df.columns if 'metrics/' in col]
    if not metric_cols or 'metrics/mAP50-95(B)' not in df.columns:
        logging.error("Lỗi: File CSV không chứa các cột metrics (ví dụ: 'metrics/mAP50-95(B)').")
        return

    # Lọc ra các dòng metrics (nếu có nhiều dòng) và sắp xếp
    # (Giả định file results.csv của YOLOv8 chỉ có 1 dòng)
    df_sorted_map = df.sort_values(by='metrics/mAP50-95(B)')
    worst_map = df_sorted_map[['metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50-95(B)']].head(5)
    
    worst_precision = df.sort_values(by='metrics/precision(B)').head(5)
    worst_recall = df.sort_values(by='metrics/recall(B)').head(5)

    # In ra "Error Analysis Notes"
    print("\n\n" + "="*40)
    print("--- Error Analysis Notes (D2-M2) ---")
    print("="*40)
    
    # Ghi chú: File CSV này (từ model.val) không có tên class,
    # nó chỉ có chỉ số tổng hợp (overall).
    # Để lấy chỉ số TỪNG CLASS, chúng ta cần đọc file CSV gốc
    # trong thư mục EVAL_RESULTS_DIR
    
    csv_per_class_path = os.path.join(EVAL_RESULTS_DIR, 'results.csv')
    try:
        df_per_class = pd.read_csv(csv_per_class_path)
        df_per_class.columns = df_per_class.columns.str.strip() # Làm sạch tên cột
        
        worst_map_class = df_per_class.sort_values(by='metrics/mAP50-95(B)').head(5)
        print("\n[GHI CHÚ 1: CÁC CLASS CÓ HIỆU SUẤT TỆ NHẤT (theo mAP50-95)]")
        print(worst_map_class[['class', 'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50-95(B)']].to_string(index=False))

    except FileNotFoundError:
        logging.warning(f"Không tìm thấy file 'results.csv' (cho từng class) tại {EVAL_RESULTS_DIR}.")
        print("\n[GHI CHÚ 1: CHỈ SỐ TỔNG HỢP (Overall)]")
        print(worst_map.to_string(index=False))

    except Exception as e:
        logging.error(f"Lỗi khi đọc file 'results.csv' (cho từng class): {e}")

    print("\n" + "="*40 + "\n")

def create_error_image_grid():
    """
    Tìm các ảnh validation (val_batch*_pred.jpg) do YOLO tạo ra
    và ghép chúng lại thành một file 'misclassified_examples.png'.
    """
    logging.info("Đang tạo ảnh 'misclassified_examples.png'...")
    
    search_pattern = os.path.join(EVAL_RESULTS_DIR, 'val_batch*_pred.jpg')
    pred_image_paths = sorted(glob.glob(search_pattern))
    
    if not pred_image_paths:
        logging.error(f"Lỗi: Không tìm thấy ảnh dự đoán nào tại {EVAL_RESULTS_DIR}")
        logging.error("Hãy kiểm tra xem 'evaluate.py' đã chạy thành công chưa.")
        return

    images_to_stitch_paths = pred_image_paths[:NUM_IMAGES_IN_GRID]
    
    try:
        pil_images = [Image.open(p) for p in images_to_stitch_paths]
    except Exception as e:
        logging.error(f"Lỗi khi đọc ảnh: {e}")
        return

    if not pil_images:
        logging.warning("Không có ảnh nào để ghép.")
        return

    img_width, img_height = pil_images[0].size
    grid_rows = (len(pil_images) + GRID_COLS - 1) // GRID_COLS
    grid_img = Image.new('RGB', (GRID_COLS * img_width, grid_rows * img_height))
    
    for i, img in enumerate(pil_images):
        row = i // GRID_COLS
        col = i % GRID_COLS
        grid_img.paste(img, (col * img_width, row * img_height))

    grid_img.save(OUTPUT_IMAGE_PATH)
    logging.info(f"Đã lưu ảnh phân tích lỗi tại: {OUTPUT_IMAGE_PATH}")


def main():
    logging.info("--- Bắt đầu Task D2-M2: Phân tích lỗi ---")
    
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    # Chạy phân tích CSV
    analyze_metrics_csv()
    
    # Chạy ghép ảnh (Phần này đã chạy đúng ở lần trước)
    create_error_image_grid()
    
    logging.info("--- Phân tích lỗi hoàn tất ---")

if __name__ == "__main__":
    main()
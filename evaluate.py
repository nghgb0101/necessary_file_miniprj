import os
import shutil
import logging
import pandas as pd
import torch
import sys
from ultralytics import YOLO
#Test set không có label -> chọn validation set để chạy
# --- Cấu hình ---
# CHỌN MODEL BẠN MUỐN ĐÁNH GIÁ:
# (Giả định chúng ta dùng model từ Run 2)
MODEL_PATH = os.path.join('runs', 'detect', 'traffic_sign_exp2', 'weights', 'best.pt')

REPORTS_DIR = 'reports'
CSV_OUTPUT_PATH = os.path.join(REPORTS_DIR, 'test_results.csv')
CM_OUTPUT_PATH = os.path.join(REPORTS_DIR, 'confusion_matrix_full.png')

# --- Thiết lập Logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    logging.info(f"--- Bắt đầu Task D2-M1: Đánh giá toàn bộ (trên Validation Set) ---")
    
    # 1. Kiểm tra GPU
    if not torch.cuda.is_available():
        logging.error("❌ LỖI: Không tìm thấy GPU (CUDA)!")
        logging.error("Đã dừng script. Vui lòng kiểm tra cài đặt.")
        sys.exit(1)
    logging.info(f"✅ GPU (CUDA) đã được phát hiện: {torch.cuda.get_device_name(0)}")

    # 2. Tìm đường dẫn file config 'data.yaml'
    try:
        # Giả định script này nằm trong thư mục 'scripts/'
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        # Nếu chạy tương tác
        project_root = os.path.dirname(os.getcwd())
        
    data_yaml_path = os.path.join(project_root, 'data.yaml')

    # 3. Tạo thư mục reports
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    # 4. Kiểm tra file
    if not os.path.exists(MODEL_PATH):
        logging.error(f"Lỗi: Không tìm thấy model tại: {MODEL_PATH}")
        logging.error("Vui lòng chạy 'retrain.py' (Run 2) trước.")
        sys.exit(1)
        
    if not os.path.exists(data_yaml_path):
        logging.error(f"Lỗi: Không tìm thấy file 'data.yaml' tại: {data_yaml_path}")
        logging.error("Vui lòng chạy script 'create_yaml.py' trước.")
        sys.exit(1)

    # 5. Tải model
    try:
        model = YOLO(MODEL_PATH)
        logging.info(f"Tải model thành công từ: {MODEL_PATH}")
    except Exception as e:
        logging.error(f"Lỗi khi tải model: {e}")
        sys.exit(1)

    # 6. Chạy Validation (model.val())
    # Đây là hàm tự động chạy inference và so sánh với nhãn để tính metrics
    logging.info("Bắt đầu chạy đánh giá trên 'val' split. Quá trình này sẽ mất vài phút...")
    try:
        metrics = model.val(
            data=data_yaml_path,
            split='val',            # Chỉ định chạy trên tập validation
            save_json=True,         # Lưu kết quả (เผื่อ cần)
            save_conf=True,         # Tạo confusion matrix
            name='full_eval_results' # Tên thư mục lưu kết quả tạm
        )
        
        logging.info(f"Đã chạy đánh giá xong. Kết quả tạm được lưu tại: {metrics.save_dir}")

        # 7. In các metrics mong muốn
        # 'accuracy' không phải là chỉ số chuẩn cho detection, chúng ta dùng mAP
        print("\n\n" + "="*30)
        print("--- KẾT QUẢ ĐÁNH GIÁ (Metrics) ---")
        
        # Lấy các chỉ số chính (overall)
        p = metrics.box.p[0]  # Precision
        r = metrics.box.r[0]  # Recall
        f1 = metrics.box.f1[0] # F1-score
        map50_95 = metrics.box.map
        map50 = metrics.box.map50
        
        print(f"  > Precision (P):       {p:.5f}")
        print(f"  > Recall (R):          {r:.5f}")
        print(f"  > F1-Score:            {f1:.5f}")
        print("  ---------------------------------")
        print(f"  > mAP50-95 (Chỉ số chính): {map50_95:.5f}")
        print(f"  > mAP50 (Giống PASCAL VOC): {map50:.5f}")
        print("="*30 + "\n")

        # 8. Xử lý file đầu ra
        
        # a. Lưu file CSV
        # Chuyển dictionary kết quả thành DataFrame
        results_df = pd.DataFrame.from_dict(metrics.results_dict, orient='index').T
        results_df.to_csv(CSV_OUTPUT_PATH, index=False)
        logging.info(f"Đã lưu tóm tắt metrics tại: {CSV_OUTPUT_PATH}")

        # b. Lưu Confusion Matrix
        # Tìm file confusion matrix đã được tạo tự động bởi .val()
        cm_source_path = os.path.join(metrics.save_dir, 'confusion_matrix.png')
        if os.path.exists(cm_source_path):
            # Sao chép nó đến thư mục 'reports' mong muốn
            shutil.copy(cm_source_path, CM_OUTPUT_PATH)
            logging.info(f"Đã sao chép Confusion Matrix tại: {CM_OUTPUT_PATH}")
        else:
            logging.warning("Không tìm thấy file 'confusion_matrix.png' đã tạo.")

        logging.info("\n--- HOÀN THÀNH (Đánh giá) ---")

    except Exception as e:
        logging.error(f"Lỗi trong quá trình đánh giá: {e}")
        import traceback
        logging.error(traceback.format_exc())

if __name__ == "__main__":
    main()
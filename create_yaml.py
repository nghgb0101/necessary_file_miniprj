import os

def create_data_yaml():
    """
    Tự động tạo file data.yaml với đường dẫn tuyệt đối
    đến thư mục dataset.
    """
    
    # 1. Lấy đường dẫn thư mục hiện tại (project root)
    project_root = os.path.abspath(os.path.dirname(__file__))
    # Đi ngược lên một cấp để ra khỏi thư mục 'scripts'
    project_root = os.path.dirname(project_root)

    # 2. Tạo đường dẫn tuyệt đối đến 'yolo_dataset'
    dataset_path = os.path.join(project_root, 'data', 'yolo_dataset')
    
    # 3. (Rất quan trọng) Chuẩn hóa đường dẫn cho file YAML
    # Đổi dấu '\' (Windows) thành '/' (YOLO/Python hiểu)
    dataset_path = dataset_path.replace('\\', '/')
    
    print(f"Đường dẫn tuyệt đối (absolute path) sẽ được dùng: {dataset_path}")

    # 4. Xác định số lượng class và danh sách tên
    # Dựa trên dataset, chúng ta có 43 class, đặt tên là '0', '1', ..., '42'
    num_classes = 43
    class_names = [str(i) for i in range(num_classes)]

    # 5. Tạo nội dung cho file .yaml
    yaml_content = f"""
# Cấu hình dataset cho YOLO
# File này được tạo tự động bởi scripts/create_yaml.py

# Đường dẫn (Path)
# Lưu ý: BẮT BUỘC là đường dẫn tuyệt đối đến thư mục 'yolo_dataset'
path: {dataset_path}

# Đường dẫn tương đối (so với 'path' ở trên)
train: train/images
val: val/images
# test: (không bắt buộc, chúng ta có thể dùng 'val' để test)

# Thông tin lớp (Classes)
nc: {num_classes}
names: {class_names}
"""

    # 6. Ghi file ra thư mục gốc
    output_path = os.path.join(project_root, 'data.yaml')
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(yaml_content)
        
        print(f"\n--- THÀNH CÔNG! ---")
        print(f"Đã tạo file 'data.yaml' tại: {output_path}")
        
    except Exception as e:
        print(f"\n--- LỖI ---")
        print(f"Không thể ghi file 'data.yaml': {e}")

# Chạy hàm main
if __name__ == "__main__":
    create_data_yaml()
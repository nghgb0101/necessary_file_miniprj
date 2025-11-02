import ultralytics
import cv2
import pandas

print("--- Thư viện Ultralytics (YOLO) ---")
ultralytics.checks() # Hàm kiểm tra của YOLO
print(f"OpenCV version: {cv2.__version__}")
print(f"Pandas version: {pandas.__version__}")
import torch
print(torch.__version__)
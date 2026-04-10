from ultralytics import YOLO
import os

if __name__ == '__main__':
    model_path = r"runs\detect\accident_modelYolo2\weights\best.pt"
    
    if not os.path.exists(model_path):
        print(f"Lỗi: Không tìm thấy file tại {model_path}.")
    else:
        model = YOLO(model_path)
        results = model.track(
            source="clipaccident1.mp4", 
            #cự ly xa
            #conf=0.6,  
            #cự ly gần
            conf=0.7         
            iou=0.65,          
            imgsz=1280,         
            show=False,         
            save=True,         
            tracker="bytetrack.yaml",
            device=0    
        )

        print("XONG!")

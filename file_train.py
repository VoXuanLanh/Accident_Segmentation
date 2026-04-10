from ultralytics import YOLO
def main():
#    model = YOLO("yolov8n.pt") 

#    results = model.train(data="data.yaml", epochs=300, imgsz=720, batch=6, device=0, name="accident_modelYolo2", workers=0)

    model = YOLO(r"runs\detect\accident_modelYolo2\weights\last.pt")
    results = model.train(resume=True)
    print("Đã train xong!")
if __name__ == '__main__':
    main()
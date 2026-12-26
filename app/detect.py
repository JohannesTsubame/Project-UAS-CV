from ultralytics import YOLO

model = YOLO("../notebooks/runs/detect/model/yolo26n-fashion-3844-10epochs.pt-3/weights/best.pt")

def detect_outfit(image, conf=0.3):
    annotated = image.copy()


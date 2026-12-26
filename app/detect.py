from ultralytics import YOLO
from PIL import Image
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent

MODEL_DIR = SCRIPT_DIR.parent / "notebooks" / "runs" / "detect" / "model"
model = YOLO(f"{MODEL_DIR}/yolo26n-fashion-3844-10epochs.pt-3/weights/best.pt")

def yolo_to_dict(res)->list:
    daftar = []
    for box in res.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()   
        daftar.append({
            "label": res.names[int(box.cls[0])],   
            "confidence": round(float(box.conf[0]), 2),
            "x1" : int(x1),
            "y1" : int(y1),
            "x2" : int(x2),
            "y2" : int(y2)
        })
    return daftar

def detect_outfit(image, conf_threshold=0.3):
    """Take a PIL image, return (annotated PIL image, list of dicts)."""
    res = model(image.convert("RGB"), conf=max(conf_threshold, 0.001))[0]
    annotated = Image.fromarray(res.plot()[..., ::-1])  # BGR -> RGB
    return annotated, yolo_to_dict(res)


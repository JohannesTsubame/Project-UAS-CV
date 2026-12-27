import base64
import io
from threading import Lock

import gradio as gr
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, ImageOps

from app import demo
from detect import detect_outfit

app = FastAPI()
model_lock = Lock()  

@app.post("/detect")
def detect_endpoint(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.3, ge=0.0, le=1.0),
):
    try:
        image = ImageOps.exif_transpose(Image.open(file.file)).convert("RGB")
    except OSError:
        raise HTTPException(status_code=400, detail="Invalid image file")

    with model_lock:
        annotated, detections = detect_outfit(image, conf_threshold)

    buffer = io.BytesIO()
    annotated.save(buffer, format="PNG")
    return {
        "detections": detections,
        "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }

app = gr.mount_gradio_app(app, demo, path="/ui")
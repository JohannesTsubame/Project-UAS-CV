import base64
import csv
import io
import os
import tempfile

import gradio as gr
import requests
from PIL import Image

COLUMNS = ["label", "confidence", "x1", "y1", "x2", "y2"]
API_URL = os.getenv(
    "API_URL", f"http://127.0.0.1:{os.getenv('PORT', '8000')}/detect"
)


def detect(image, conf_threshold):
    """Send the image to the FastAPI endpoint."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    try:
        response = requests.post(
            API_URL,
            files={"file": ("image.png", buffer.getvalue(), "image/png")},
            data={"conf_threshold": conf_threshold},
            timeout=120,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise gr.Error(f"Detection request failed: {error}")

    result = response.json()
    annotated = Image.open(io.BytesIO(base64.b64decode(result["image"])))
    rows = [[d[column] for column in COLUMNS] for d in result["detections"]]
    return annotated, rows


def save_csv(rows):
    with tempfile.NamedTemporaryFile(
        "w", suffix=".csv", prefix="detections_", delete=False,
        newline="", encoding="utf-8",
    ) as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    return f.name


def save_image(image):
    with tempfile.NamedTemporaryFile(
        suffix=".png", prefix="detections_", delete=False
    ) as f:
        image.save(f, format="PNG")
    return f.name


def run(image, conf_threshold):
    if image is None:
        raise gr.Error("Upload an image first.")
    if conf_threshold is None:
        conf_threshold = 0.0
    annotated, rows = detect(image, conf_threshold)
    return (
        annotated,
        gr.update(value=save_image(annotated), interactive=True),
        gr.update(value=save_csv(rows), interactive=True),
        gr.update(value=rows),
    )


def clear():
    no_file = gr.update(value=None, interactive=False)
    return None, no_file, no_file, gr.update(value=None)


with gr.Blocks(title="Clothing detection") as demo:
    gr.Markdown("# Clothing detection")

    with gr.Row():
        # Left column: input
        with gr.Column():
            input_image = gr.Image(label="Input image", type="pil")
            conf_input = gr.Number(
                label="Confidence threshold",
                value=0.3, minimum=0.0, maximum=1.0, step=0.05,
            )
            detect_button = gr.Button("Detect clothing", variant="primary")
            clear_button = gr.Button("Clear image")

        # Right column: result, download button, table
        with gr.Column():
            output_image = gr.Image(label="Detection result", interactive=False)
            image_button = gr.DownloadButton("Download image", interactive=False)
            table = gr.Dataframe(
                headers=COLUMNS, label="Detected items", interactive=False
            )
            download_button = gr.DownloadButton("Download CSV", interactive=False)

    outputs = [output_image, image_button, download_button, table]
    detect_button.click(run, inputs=[input_image, conf_input], outputs=outputs)
    clear_button.click(lambda: None, outputs=input_image)
    input_image.change(clear, outputs=outputs)  # drop old results
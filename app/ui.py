import csv
import tempfile

import gradio as gr

COLUMNS = ["item", "confidence", "x_min", "y_min", "x_max", "y_max"]


def detect(image):
    """Placeholder: replace with your model or API call.

    Must return (annotated_image, rows), with each row matching COLUMNS.
    """
    rows = [
        ["shirt", 0.95, 10, 20, 200, 220],
        ["pants", 0.88, 30, 230, 190, 480],
    ]
    return image, rows


def save_csv(rows):
    with tempfile.NamedTemporaryFile(
        "w", suffix=".csv", prefix="detections_", delete=False,
        newline="", encoding="utf-8",
    ) as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    return f.name


def run(image):
    if image is None:
        raise gr.Error("Upload an image first.")
    annotated, rows = detect(image)
    return (
        annotated,
        gr.update(value=save_csv(rows), interactive=True),
        gr.update(value=rows),
    )


def clear():
    return None, gr.update(value=None, interactive=False), gr.update(value=None)


with gr.Blocks(title="Clothing Detection") as demo:
    gr.Markdown("# Clothing Detection")
    gr.Markdown("### Jonathan Andrew Wijaya - 310124023844")

    with gr.Row():
        # Left column: input
        with gr.Column():
            input_image = gr.Image(label="Input image", type="pil")
            detect_button = gr.Button("Detect clothing", variant="primary")
            clear_button = gr.Button("Clear image")

        # Right column: result, download button, table
        with gr.Column():
            output_image = gr.Image(label="Detection result", interactive=False)
            download_button = gr.DownloadButton("Download CSV", interactive=False)
            table = gr.Dataframe(
                headers=COLUMNS, label="Detected items", interactive=False
            )

    outputs = [output_image, download_button, table]
    detect_button.click(run, inputs=input_image, outputs=outputs)
    clear_button.click(lambda: None, outputs=input_image)
    input_image.change(clear, outputs=outputs)  # drop old results


if __name__ == "__main__":
    demo.launch()
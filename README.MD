# Fashion Detection App
This is an app that detect clothing in an image using a finetuned yolo26n model from a huggingface dataset (https://huggingface.co/datasets/detection-datasets/fashionpedia). <br>
the app use Gradio as an interface and fastapi as the backend

## How to Run 

clone the repo and cd into the repo
```
git clone https://github.com/JohannesTsubame/Project-UAS-CV.git
cd Project-UAS-CV
```

install dependecies using uv <br> 
install uv at https://docs.astral.sh/uv/getting-started/installation/
```
uv sync
```

or using regular pip 
```
python -m venv .venv
.venv\Scripts\activate.ps1 # or the CMD equivalent
pip install -r requirements.txt
```

### Running the Gradio app
Run the uvicorn server
```
uvicorn main:app --port 8000
```

Open the website at this endpoint
```
http://127.0.0.1:8000/ui/
```

### Running the detection app for tugas
Change into tugas directory
``` 
cd tugas-cv-310124023844/
```

run the script
```
python deteksi.py
```

### Misc Stuff
Video Link : https://youtu.be/FcaOu6dZZBI?si=EScvXVddRh3grbkB
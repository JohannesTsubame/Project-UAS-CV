from datetime import datetime

print(f"NIM : 310124023844")
print(f"Waktu : {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}") 

from ultralytics import YOLO
from pathlib import Path
from util import result_to_csv

model = YOLO("./best.pt")

result = model.predict("./foto/", conf=0.3, stream=True)

for i, res in enumerate(result):
    res.save(filename=f"hasil/hasil_{i+1}.jpg")
    result_to_csv(res=res, i=i) 

print("Results saved to hasil")
import pandas as pd

def result_to_csv(res, i)->list: # inti
    res_dict = []
    for box in res.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()   
        res_dict.append({
            "label": res.names[int(box.cls[0])],   
            "confidence": round(float(box.conf[0]), 2),
            "x1" : int(x1),
            "y1" : int(y1),
            "x2" : int(x2),
            "y2" : int(y2)
        })

    df = pd.DataFrame(res_dict)
    df = df.set_index("label")
    df.to_csv(f"./csv-deteksi/deteksi_{i+1}.csv")
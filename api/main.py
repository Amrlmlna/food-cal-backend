import io
import json
import os
from typing import List

import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from ultralytics import YOLO

# Initialize FastAPI
app = FastAPI(title="CalTracker API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model - Custom trained YOLOv11n on Indonesian food dataset
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "best.pt")
try:
    model = YOLO(MODEL_PATH)
    print(f"Model loaded: {MODEL_PATH}")
    print(f"Classes: {len(model.names)} Indonesian food classes")
except Exception as e:
    print(f"Warning: Model not found at {MODEL_PATH}. Using default yolo11n.pt. Error: {e}")
    model = YOLO("yolo11n.pt")

# Load Calorie Map
CALORIE_MAP_PATH = os.path.join(os.path.dirname(__file__), "..", "training", "calorie_map.json")
with open(CALORIE_MAP_PATH, "r") as f:
    calorie_map = json.load(f)

@app.get("/")
async def root():
    return {
        "message": "CalTracker API is running",
        "model": os.path.basename(MODEL_PATH),
        "classes": len(model.names),
        "status": "ready"
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...), confidence: float = 0.25):
    # Read image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    
    # Run Inference
    results = model(image, conf=confidence)
    
    predictions = []
    total_calories = 0
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            
            # Get calorie data
            cal_info = calorie_map.get(label, {"calories": 100, "display_name": label, "unit": "portion"})
            
            predictions.append({
                "label": cal_info["display_name"],
                "confidence": conf,
                "bbox": xyxy,
                "calories": cal_info["calories"],
                "unit": cal_info["unit"]
            })
            
            total_calories += cal_info["calories"]
            
    return {
        "predictions": predictions,
        "total_calories": total_calories,
        "item_count": len(predictions)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from PIL import Image
import io
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Detection(BaseModel):
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

class DetectResponse(BaseModel):
    detections: List[Detection]

@app.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    results = model(img, imgsz=640)[0]

    detections: List[Detection] = []

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_idx = int(box.cls[0])
        label = model.names[cls_idx]

        if conf < 0.4:
            continue

        detections.append(Detection(
            label=label,
            confidence=conf,
            x1=int(x1),
            y1=int(y1),
            x2=int(x2),
            y2=int(y2),
        ))

    return DetectResponse(detections=detections)

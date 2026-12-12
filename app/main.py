"""Food-101 classifier API. Preprocessing and model come from kaggle/train.py."""
import json
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

from train import build_model, load_image, to_input

HERE = Path(__file__).parent
METRICS = json.loads((HERE / "metrics.json").read_text())
KEYS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

Image.MAX_IMAGE_PIXELS = 20_000_000  # the API is public: refuse huge images (PIL errors above 2x this)
torch.set_num_threads(2)
ckpt = torch.load(HERE / "model.pt", map_location="cpu", weights_only=True)
CLASSES = ckpt["classes"]
model = build_model(len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()
slots = threading.Semaphore(2)  # 2 vCPUs: extra requests wait instead of using up the RAM

app = FastAPI(title="FA23-BCS-046 Food-101")


@app.get("/")
async def home():
    return {"app": "Food-101 classifier", "endpoints": ["GET /accuracy", "POST /predict"]}


@app.get("/accuracy")
async def accuracy():  # async: still answers when all prediction threads are busy
    return {k: METRICS[k] for k in KEYS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    if not slots.acquire(timeout=60):
        raise HTTPException(503, "busy, try again")
    try:
        try:
            pixels = load_image(image.file)
        except Exception:
            raise HTTPException(400, "could not read the image")
        with torch.inference_mode():
            probs = model(to_input(torch.tensor(pixels)[None])).softmax(1)[0]
    finally:
        slots.release()
    conf, i = probs.max(0)
    return {"label": CLASSES[i], "confidence": round(conf.item(), 4)}

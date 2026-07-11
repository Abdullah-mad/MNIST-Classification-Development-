import io
import os

import numpy as np
from fastapi import FastAPI, File, UploadFile
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model

app = FastAPI(title="MNIST ANN API", version="1.0")
MODEL_PATH = "mnist_ann.keras"

if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
else:
    model = None


@app.get("/")
def home():
    return {"message": "MNIST ANN API is running", "model_loaded": model is not None}


@app.post("/predict")
async def predict_digit(file: UploadFile = File(...)):
    if model is None:
        return {"error": "Model not found. Train the model first by running python train_model.py"}

    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("L")
    image = ImageOps.invert(image)
    image = image.resize((28, 28))

    image_array = np.array(image, dtype="float32") / 255.0
    image_array = image_array.reshape(1, 28 * 28)

    prediction = model.predict(image_array, verbose=0)[0]
    predicted_digit = int(np.argmax(prediction))
    confidence = float(np.max(prediction))

    return {
        "prediction": predicted_digit,
        "confidence": confidence,
        "probabilities": [float(p) for p in prediction],
    }

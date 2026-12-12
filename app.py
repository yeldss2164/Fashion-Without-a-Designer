import os
from typing import Annotated

import joblib
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Fashion Style API")

pca = joblib.load("models/pca.pkl")

model = joblib.load(
    os.getenv("MODEL_PATH", "models/classifier.pkl")
)

names = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

Pixel = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class ImageData(BaseModel):
    pixels: list[Pixel] = Field(min_length=784, max_length=784)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(data: ImageData):

    image = np.array(data.pixels).reshape(1, -1)

    features = pca.transform(image)

    probabilities = model.predict_proba(features)[0]
    top = probabilities.argsort()[-3:][::-1]

    return {
        "prediction": names[model.classes_[top[0]]],
        "confidence": float(probabilities[top[0]]),
        "recommendations": [
            names[model.classes_[i]] for i in top
        ]
    }
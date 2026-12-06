import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path(os.environ.get("MODEL_DIR", "/models")) / "model.pkl"

FEATURES = ["latitude", "longitude", "accommodates", "bathrooms",
            "bedrooms", "beds", "minimum_nights",
            "neighbourhood_cleansed", "property_type", "room_type"]

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Готовый Pipeline загружается один раз при старте, обучения здесь нет
    with open(MODEL_PATH, "rb") as f:
        state["pipeline"] = pickle.load(f)
    yield


app = FastAPI(title="Airbnb price API", lifespan=lifespan)


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: Optional[float] = None
    bedrooms: Optional[float] = None
    beds: Optional[float] = None
    minimum_nights: Optional[float] = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(listing: Listing):
    row = {k: (np.nan if v is None else v) for k, v in listing.model_dump().items()}
    X = pd.DataFrame([row], columns=FEATURES)
    price = float(state["pipeline"].predict(X)[0])
    return {"price": round(price, 2)}
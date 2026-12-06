import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

S3_ENDPOINT_URL = os.environ.get("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
S3_REGION = os.environ.get("S3_REGION", "ru-central1")
S3_BUCKET = os.environ["S3_BUCKET"]
S3_KEY = os.environ["S3_KEY"]
MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))

TARGET = "price"
NUM_FEATURES = ["latitude", "longitude", "accommodates", "bathrooms",
                "bedrooms", "beds", "minimum_nights"]
CAT_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name=S3_REGION,
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), NUM_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ]
    )
    regressor = TransformedTargetRegressor(
        regressor=RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", regressor)])


def main():
    print(f"Reading s3://{S3_BUCKET}/{S3_KEY}")
    df = read_s3_csv(S3_BUCKET, S3_KEY)

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)
    print(f"MAE:    {mean_absolute_error(y_test, pred):.2f}")
    print(f"RMSE:   {np.sqrt(mean_squared_error(y_test, pred)):.2f}")
    print(f"R2:     {r2_score(y_test, pred):.3f}")
    print(f"R2 (log price): {r2_score(np.log1p(y_test), np.log1p(pred)):.3f}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
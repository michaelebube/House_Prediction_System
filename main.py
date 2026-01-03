"""
FastAPI Backend for House Price Prediction System
"""

import pickle
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import List, Optional


# Initialize FastAPI app
app = FastAPI(
    title="House Price Prediction API",
    description="Predict California house prices using machine learning",
    version="1.0.0",
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get the base directory
BASE_DIR = Path(__file__).resolve().parent

# Load model and scaler at startup
model = None
scaler = None
feature_names = None


def load_model_artifacts():
    """Load the trained model and scaler"""
    global model, scaler, feature_names

    model_path = BASE_DIR / "model" / "house_price_model.pkl"
    scaler_path = BASE_DIR / "model" / "scaler.pkl"
    features_path = BASE_DIR / "model" / "feature_names.pkl"

    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        with open(features_path, "rb") as f:
            feature_names = pickle.load(f)
        print("Model artifacts loaded successfully!")
    except FileNotFoundError as e:
        print(
            f"Warning: Model files not found. Please run train_model.py first. Error: {e}"
        )


# Load model on startup
load_model_artifacts()


# Pydantic models for request/response validation
class HouseFeatures(BaseModel):
    """Input features for house price prediction"""

    MedInc: float = Field(
        ..., description="Median income in block group (in $10,000s)", ge=0
    )
    HouseAge: float = Field(..., description="Median house age in block group", ge=0)
    AveRooms: float = Field(
        ..., description="Average number of rooms per household", ge=0
    )
    AveBedrms: float = Field(
        ..., description="Average number of bedrooms per household", ge=0
    )
    Population: float = Field(..., description="Block group population", ge=0)
    AveOccup: float = Field(
        ..., description="Average number of household members", ge=0
    )
    Latitude: float = Field(..., description="Block group latitude", ge=32, le=42)
    Longitude: float = Field(..., description="Block group longitude", ge=-125, le=-114)

    class Config:
        json_schema_extra = {
            "example": {
                "MedInc": 8.3252,
                "HouseAge": 41.0,
                "AveRooms": 6.984,
                "AveBedrms": 1.024,
                "Population": 322.0,
                "AveOccup": 2.556,
                "Latitude": 37.88,
                "Longitude": -122.23,
            }
        }


class PredictionResponse(BaseModel):
    """Response model for predictions"""

    predicted_price: float = Field(..., description="Predicted house price in USD")
    predicted_price_formatted: str = Field(..., description="Formatted price string")
    confidence_info: str = Field(
        ..., description="Information about prediction confidence"
    )


class HealthResponse(BaseModel):
    """Health check response"""

    status: str
    model_loaded: bool
    version: str


class FeatureInfo(BaseModel):
    """Feature information"""

    name: str
    description: str
    example_value: float


# Mount static files
static_path = BASE_DIR / "static"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


@app.get("/", response_class=FileResponse)
async def serve_frontend():
    """Serve the frontend HTML page"""
    html_path = BASE_DIR / "static" / "index.html"
    if html_path.exists():
        return FileResponse(str(html_path))
    return {
        "message": "Welcome to House Price Prediction API. Visit /docs for API documentation."
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health status"""
    return HealthResponse(
        status="healthy", model_loaded=model is not None, version="1.0.0"
    )


@app.get("/features", response_model=List[FeatureInfo])
async def get_features():
    """Get information about input features"""
    features = [
        FeatureInfo(
            name="MedInc",
            description="Median income in block group (in $10,000s)",
            example_value=8.3252,
        ),
        FeatureInfo(
            name="HouseAge",
            description="Median house age in block group (years)",
            example_value=41.0,
        ),
        FeatureInfo(
            name="AveRooms",
            description="Average number of rooms per household",
            example_value=6.984,
        ),
        FeatureInfo(
            name="AveBedrms",
            description="Average number of bedrooms per household",
            example_value=1.024,
        ),
        FeatureInfo(
            name="Population", description="Block group population", example_value=322.0
        ),
        FeatureInfo(
            name="AveOccup",
            description="Average number of household members",
            example_value=2.556,
        ),
        FeatureInfo(
            name="Latitude",
            description="Block group latitude (32-42 for California)",
            example_value=37.88,
        ),
        FeatureInfo(
            name="Longitude",
            description="Block group longitude (-125 to -114 for California)",
            example_value=-122.23,
        ),
    ]
    return features


@app.post("/predict", response_model=PredictionResponse)
async def predict_price(features: HouseFeatures):
    """
    Predict house price based on input features.

    The predicted price is for California houses based on the California Housing Dataset.
    Prices are returned in USD.
    """
    if model is None or scaler is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please ensure the model is trained and files exist.",
        )

    try:
        # Prepare features in the correct order
        feature_array = np.array(
            [
                [
                    features.MedInc,
                    features.HouseAge,
                    features.AveRooms,
                    features.AveBedrms,
                    features.Population,
                    features.AveOccup,
                    features.Latitude,
                    features.Longitude,
                ]
            ]
        )

        # Scale features
        scaled_features = scaler.transform(feature_array)

        # Make prediction (model predicts in $100,000s)
        prediction = model.predict(scaled_features)[0]

        # Convert to actual price (multiply by 100,000)
        predicted_price = prediction 

        # Ensure non-negative price
        predicted_price = max(0, predicted_price)

        return PredictionResponse(
            predicted_price=round(predicted_price, 2),
            predicted_price_formatted=f"${predicted_price:,.2f}",
            confidence_info="Based on California Housing Dataset (1990 census data). Actual prices may vary.",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.get("/sample-prediction")
async def sample_prediction():
    """Get a sample prediction using example values"""
    sample_features = HouseFeatures(
        MedInc=8.3252,
        HouseAge=41.0,
        AveRooms=6.984,
        AveBedrms=1.024,
        Population=322.0,
        AveOccup=2.556,
        Latitude=37.88,
        Longitude=-122.23,
    )
    return await predict_price(sample_features)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

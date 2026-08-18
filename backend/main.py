import os
import sys
import json
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.predict import predict_image, load_prediction_model
from backend.schemas import PredictionResponse, PlantMetaData, HealthStatus

app = FastAPI(
    title="Medicinal Plant & Raw Material Identification API",
    description="Deep Learning Computer Vision system for identifying medicinal plants and raw materials.",
    version="1.0.0"
)

# Enable CORS for external frontend or localhost development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Path Constants
PLANT_DATA_PATH = os.path.join(PROJECT_ROOT, "backend", "plant_data.json")
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend")
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")

# Load Plant Database
if os.path.exists(PLANT_DATA_PATH):
    with open(PLANT_DATA_PATH, "r", encoding="utf-8") as f:
        PLANT_DATABASE = json.load(f)
else:
    PLANT_DATABASE = {}

@app.on_event("startup")
async def startup_event():
    """Warm up model on server start."""
    try:
        load_prediction_model()
        print("✅ FastAPI Server: ML Model successfully initialized.")
    except Exception as e:
        print(f"⚠️ Model startup warning: {e}")

@app.get("/api/health", response_model=HealthStatus)
def health_check():
    """Health check endpoint returning model status."""
    try:
        model, class_names = load_prediction_model()
        return {
            "status": "healthy",
            "model_loaded": True,
            "backbone": model.backbone_name,
            "supported_classes": len(class_names)
        }
    except Exception as e:
        return {
            "status": f"degraded: {str(e)}",
            "model_loaded": False,
            "backbone": "unknown",
            "supported_classes": 0
        }

@app.get("/api/plants")
def list_plants():
    """Returns metadata for all supported medicinal plants."""
    return PLANT_DATABASE

@app.get("/api/plants/{class_name}")
def get_plant_details(class_name: str):
    """Returns metadata for a specific plant class."""
    key = class_name.lower().replace(" ", "_")
    if key not in PLANT_DATABASE:
        raise HTTPException(status_code=404, detail=f"Plant '{class_name}' not found in database.")
    return PLANT_DATABASE[key]

@app.post("/api/predict", response_model=PredictionResponse)
async def predict_plant_image(file: UploadFile = File(...)):
    """
    Accepts an uploaded image file, processes it via the deep learning model,
    and returns predicted class, confidence, top candidates, and botanical metadata.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image (JPEG/PNG/WEBP).")

    try:
        contents = await file.read()
        prediction = predict_image(contents, top_k=3)

        pred_class = prediction["prediction"]
        confidence = prediction["confidence"]
        raw_candidates = prediction["top_candidates"]

        # Enrich candidate list with common names
        enriched_candidates = []
        for cand in raw_candidates:
            c_key = cand["class_name"]
            c_info = PLANT_DATABASE.get(c_key, {})
            enriched_candidates.append({
                "class_name": c_key,
                "common_name": c_info.get("common_name", c_key.replace("_", " ").title()),
                "confidence": cand["confidence"]
            })

        # Fetch detailed metadata for top prediction
        plant_info = PLANT_DATABASE.get(pred_class, None)

        return {
            "status": "success",
            "prediction_class": pred_class,
            "confidence": confidence,
            "top_candidates": enriched_candidates,
            "plant_info": plant_info
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

# Mount dataset directory for sample image access
if os.path.exists(DATASET_DIR):
    app.mount("/dataset", StaticFiles(directory=DATASET_DIR), name="dataset")

# Mount frontend static files
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def read_root():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

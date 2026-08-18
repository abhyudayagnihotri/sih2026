from typing import List, Optional
from pydantic import BaseModel

class CandidateProbability(BaseModel):
    class_name: str
    common_name: str
    confidence: float

class PlantMetaData(BaseModel):
    class_name: str
    common_name: str
    scientific_name: str
    family: str
    category: str
    description: str
    active_compounds: List[str]
    traditional_uses: List[str]
    precautions: str
    visual_markers: str

class PredictionResponse(BaseModel):
    status: str
    prediction_class: str
    confidence: float
    top_candidates: List[CandidateProbability]
    plant_info: Optional[PlantMetaData] = None

class HealthStatus(BaseModel):
    status: str
    model_loaded: bool
    backbone: str
    supported_classes: int

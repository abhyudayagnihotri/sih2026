import os
import sys
import pytest
from fastapi.testclient import TestClient

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_loaded" in data

def test_list_plants():
    response = client.get("/api/plants")
    assert response.status_code == 200
    data = response.json()
    assert "tulsi" in data
    assert "neem" in data
    assert "turmeric" in data

def test_get_single_plant():
    response = client.get("/api/plants/tulsi")
    assert response.status_code == 200
    data = response.json()
    assert data["common_name"] == "Tulsi (Holy Basil)"
    assert data["scientific_name"] == "Ocimum sanctum"

def test_predict_endpoint_sample_image():
    # Make sure sample dataset exists
    from scripts.generate_sample_dataset import generate_dataset
    test_img_path = os.path.join(PROJECT_ROOT, "dataset", "test", "tulsi", "tulsi_0.png")
    if not os.path.exists(test_img_path):
        generate_dataset()

    with open(test_img_path, "rb") as img_file:
        response = client.post(
            "/api/predict",
            files={"file": ("tulsi_0.png", img_file, "image/png")}
        )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "prediction_class" in data
    assert "confidence" in data
    assert len(data["top_candidates"]) > 0

if __name__ == "__main__":
    pytest.main([__file__])

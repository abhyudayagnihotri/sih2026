import os
import sys
import json
import argparse
import torch
import torch.nn.functional as F

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ml.model import get_model
from ml.preprocessing import load_and_preprocess_image

# Global Cached Model Instance
_CACHED_MODEL = None
_CACHED_CLASS_NAMES = None

def load_prediction_model(
    model_path=os.path.join(PROJECT_ROOT, "models", "medicinal_plant_model.pth"),
    class_json_path=os.path.join(PROJECT_ROOT, "models", "class_names.json")
):
    global _CACHED_MODEL, _CACHED_CLASS_NAMES
    if _CACHED_MODEL is not None and _CACHED_CLASS_NAMES is not None:
        return _CACHED_MODEL, _CACHED_CLASS_NAMES

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at '{model_path}'. Run 'python ml/train.py' first.")

    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint.get("class_names", [])

    if not class_names and os.path.exists(class_json_path):
        with open(class_json_path, "r") as f:
            class_names = json.load(f)

    backbone_name = checkpoint.get("backbone", "efficientnet_b0")
    model = get_model(num_classes=len(class_names), backbone=backbone_name).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _CACHED_MODEL = model
    _CACHED_CLASS_NAMES = class_names
    return model, class_names

def predict_image(image_input, model=None, class_names=None, top_k=3):
    """
    Predicts the medicinal plant or material from an image.
    Returns predicted class, confidence score, and top-K candidate probabilities.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model is None or class_names is None:
        model, class_names = load_prediction_model()

    tensor = load_and_preprocess_image(image_input).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probabilities = F.softmax(logits, dim=1).squeeze(0)

    top_probs, top_indices = torch.topk(probabilities, k=min(top_k, len(class_names)))
    
    top_probs = top_probs.cpu().numpy().tolist()
    top_indices = top_indices.cpu().numpy().tolist()

    top_prediction_class = class_names[top_indices[0]]
    top_confidence = round(float(top_probs[0]), 4)

    all_candidates = []
    for prob, idx in zip(top_probs, top_indices):
        all_candidates.append({
            "class_name": class_names[idx],
            "confidence": round(float(prob), 4)
        })

    return {
        "prediction": top_prediction_class,
        "confidence": top_confidence,
        "top_candidates": all_candidates
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Medicinal Plant from Image")
    parser.add_argument("--image", type=str, required=True, help="Path to input plant image")
    args = parser.parse_args()

    result = predict_image(args.image)
    print("\n🌿 --- PREDICTION RESULT ---")
    print(json.dumps(result, indent=4))

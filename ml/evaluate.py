import os
import sys
import json
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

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
from ml.preprocessing import get_eval_transforms

def evaluate_model(
    model_path=os.path.join(PROJECT_ROOT, "models", "medicinal_plant_model.pth"),
    test_dir=os.path.join(PROJECT_ROOT, "dataset", "test")
):
    print("📊 Evaluating Medicinal Plant Deep Learning Model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at '{model_path}'. Please run 'python ml/train.py' first.")

    # Load Model Checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint.get("class_names", [])
    backbone_name = checkpoint.get("backbone", "efficientnet_b0")

    model = get_model(num_classes=len(class_names), backbone=backbone_name).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Load Test Dataset
    test_dataset = ImageFolder(root=test_dir, transform=get_eval_transforms())
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    # Metrics Calculation
    acc = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)

    print("\n=======================================================")
    print("           MODEL EVALUATION RESULTS (TEST SET)         ")
    print("=======================================================")
    print(f"Overall Accuracy : {acc * 100:.2f}%")
    print(f"Macro Precision  : {precision_macro:.4f}")
    print(f"Macro Recall     : {recall_macro:.4f}")
    print(f"Macro F1 Score   : {f1_macro:.4f}")
    print("-------------------------------------------------------")
    print(f"Weighted Precision: {precision_w:.4f}")
    print(f"Weighted Recall   : {recall_w:.4f}")
    print(f"Weighted F1 Score : {f1_w:.4f}")
    print("=======================================================\n")

    print("--- Detailed Per-Class Classification Report ---")
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    print(report)

    print("--- Confusion Matrix ---")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)

    # Return metric dictionary
    metrics = {
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(precision_macro), 4),
        "recall_macro": round(float(recall_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "confusion_matrix": cm.tolist()
    }
    return metrics

if __name__ == "__main__":
    evaluate_model()

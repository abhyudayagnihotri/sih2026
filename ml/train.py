import os
import sys
import json
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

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
from ml.preprocessing import get_train_transforms, get_eval_transforms
from scripts.generate_sample_dataset import generate_dataset

def train_model(
    data_dir=os.path.join(PROJECT_ROOT, "dataset"),
    output_dir=os.path.join(PROJECT_ROOT, "models"),
    backbone="efficientnet_b0",
    epochs=12,
    batch_size=16,
    learning_rate=1e-3,
    device=None
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training Medicinal Plant Classifier using device: {device}")

    train_path = os.path.join(data_dir, "train")
    val_path = os.path.join(data_dir, "validation")

    # Generate sample dataset if not found
    if not os.path.exists(train_path) or len(os.listdir(train_path)) == 0:
        print("📁 Dataset not found or empty. Generating sample dataset...")
        generate_dataset()

    os.makedirs(output_dir, exist_ok=True)

    # Datasets and Loaders
    train_dataset = ImageFolder(root=train_path, transform=get_train_transforms())
    val_dataset = ImageFolder(root=val_path, transform=get_eval_transforms())

    class_names = train_dataset.classes
    num_classes = len(class_names)

    print(f"🌿 Supported Medicinal Plant/Material Classes ({num_classes}): {class_names}")

    # Save class names JSON
    class_json_path = os.path.join(output_dir, "class_names.json")
    with open(class_json_path, "w") as f:
        json.dump(class_names, f, indent=4)
    print(f"💾 Saved class mapping to '{class_json_path}'")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Initialize Model
    model = get_model(num_classes=num_classes, backbone=backbone, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_acc = 0.0
    best_model_path = os.path.join(output_dir, "medicinal_plant_model.pth")
    start_time = time.time()

    print("\n--- Starting Deep Learning Fine-Tuning Loop ---")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += torch.sum(preds == labels.data).item()
            total_train += labels.size(0)

        scheduler.step()

        epoch_loss = running_loss / total_train
        epoch_acc = (correct_train / total_train) * 100.0

        # Validation Phase
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += torch.sum(preds == labels.data).item()
                total_val += labels.size(0)

        val_epoch_loss = val_loss / total_val
        val_epoch_acc = (correct_val / total_val) * 100.0

        print(f"Epoch [{epoch:02d}/{epochs:02d}] - "
              f"Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% || "
              f"Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.2f}%")

        if val_epoch_acc >= best_acc:
            best_acc = val_epoch_acc
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_epoch_acc,
                "class_names": class_names,
                "backbone": model.backbone_name
            }
            torch.save(checkpoint, best_model_path)

    elapsed = time.time() - start_time
    print(f"\n🎉 Training Complete in {elapsed:.2f}s! Best Validation Accuracy: {best_acc:.2f}%")
    print(f"📦 Trained model checkpoint saved to: '{best_model_path}'")
    return best_model_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Medicinal Plant Identification Deep Learning Model")
    parser.add_argument("--epochs", type=int, default=12, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for dataloaders")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--backbone", type=str, default="efficientnet_b0", help="Model backbone: efficientnet_b0, resnet18")
    args = parser.parse_args()

    train_model(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr, backbone=args.backbone)

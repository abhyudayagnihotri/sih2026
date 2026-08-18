import torch
import torch.nn as nn
import torchvision.models as models

class MedicinalPlantClassifier(nn.Module):
    """
    Deep Learning Classification Model for Medicinal Plants & Raw Materials.
    Uses Transfer Learning with EfficientNet-B0 (or ResNet18 fallback).
    """
    def __init__(self, num_classes=12, backbone="efficientnet_b0", pretrained=True):
        super(MedicinalPlantClassifier, self).__init__()
        self.backbone_name = backbone
        self.num_classes = num_classes

        if backbone == "efficientnet_b0":
            try:
                weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
                base_model = models.efficientnet_b0(weights=weights)
                in_features = base_model.classifier[1].in_features
                base_model.classifier = nn.Identity()
                self.backbone = base_model
            except Exception as e:
                print(f"⚠️ Could not load pretrained EfficientNet-B0 weights ({e}). Falling back to custom CNN backbone.")
                self.backbone = self._create_custom_backbone()
                in_features = 512
                self.backbone_name = "custom_cnn"

        elif backbone == "resnet18":
            try:
                weights = models.ResNet18_Weights.DEFAULT if pretrained else None
                base_model = models.resnet18(weights=weights)
                in_features = base_model.fc.in_features
                base_model.fc = nn.Identity()
                self.backbone = base_model
            except Exception as e:
                print(f"⚠️ Could not load pretrained ResNet18 weights ({e}). Falling back to custom CNN backbone.")
                self.backbone = self._create_custom_backbone()
                in_features = 512
                self.backbone_name = "custom_cnn"
        else:
            self.backbone = self._create_custom_backbone()
            in_features = 512
            self.backbone_name = "custom_cnn"

        # Custom Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )

    def _create_custom_backbone(self):
        """Fallback lightweight 4-layer CNN backbone if pretrained weights are offline."""
        return nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 112x112

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 56x56

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 28x28

            nn.Conv2d(128, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

    def freeze_backbone(self):
        """Freeze feature extraction layers for initial classifier head training."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all layers for full end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def forward(self, x):
        features = self.backbone(x)
        # Ensure 2D tensor (batch_size, in_features)
        if len(features.shape) > 2:
            features = torch.flatten(features, 1)
        logits = self.classifier(features)
        return logits

def get_model(num_classes=12, backbone="efficientnet_b0", pretrained=True):
    return MedicinalPlantClassifier(num_classes=num_classes, backbone=backbone, pretrained=pretrained)

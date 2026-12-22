import torch
import torch.nn as nn
from torchvision import models


def build_mobilenet_classifier(num_classes: int) -> nn.Module:
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    for param in model.features.parameters():
        param.requires_grad = False
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


if __name__ == "__main__":
    net = build_mobilenet_classifier(num_classes=5)
    dummy = torch.randn(2, 3, 224, 224)
    print("Output shape:", net(dummy).shape)

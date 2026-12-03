"""Models output logits, with no softmax before CrossEntropyLoss."""

from torch import nn
from torchvision.models import resnet18, vit_b_16
from torchvision.models.resnet import BasicBlock, ResNet


class SqueezeExcitation(nn.Module):
    """Learn per-channel gates from global pooled features (reduction=16)."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                  nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True),
                                  nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, features):
        return features * self.gate(features)


class SEBasicBlock(BasicBlock):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.se = SqueezeExcitation(self.bn2.num_features)

    def forward(self, inputs):
        identity = inputs if self.downsample is None else self.downsample(inputs)
        features = self.relu(self.bn1(self.conv1(inputs)))
        features = self.se(self.bn2(self.conv2(features)))
        return self.relu(features + identity)


class SmallCNN(nn.Module):
    """Three blocks, each containing two 3x3 convolutions and pooling."""

    def __init__(self):
        super().__init__()
        blocks = []
        in_channels = 3
        for out_channels in (32, 64, 128):
            for _ in range(2):
                blocks.extend([
                    nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                ])
                in_channels = out_channels
            blocks.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, 10)

    def forward(self, images):
        features = self.pool(self.features(images)).flatten(1)
        return self.classifier(features)


def build_model(name):
    if name == "cnn":
        return SmallCNN()
    if name in {"resnet18", "se_resnet18"}:
        model = (resnet18(weights=None, num_classes=10) if name == "resnet18"
                 else ResNet(SEBasicBlock, [2, 2, 2, 2], num_classes=10))
        # Keep 32x32 resolution in the stem instead of downsampling twice.
        model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        model.maxpool = nn.Identity()
        return model
    if name == "vit_b16":
        # Construct without a network request; resume/evaluation uses checkpoint weights.
        model = vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, 10)
        return model
    raise ValueError(f"Unsupported model: {name}")

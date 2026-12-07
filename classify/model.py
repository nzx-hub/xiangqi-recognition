# -*- coding: utf-8 -*-
"""模型：默认用一个 ~0.3M 参数的轻量 CNN。

为什么不用 ResNet18 起步：
    本任务是 64×64、15 类的封闭集，字形差异是主信号，ImageNet 预训练带来的收益有限，
    而 ResNet18 的 11M 参数在几千张合成样本上反而更容易过拟合。
    先用小模型把链路跑通、把指标站稳，再按需换大模型（--arch resnet18 已支持）。
"""
from typing import Tuple

import torch
import torch.nn as nn


def conv_bn(cin: int, cout: int, k: int = 3, s: int = 1, p: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, p, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """64 -> 32 -> 16 -> 8 -> GAP -> FC。

    三个下采样阶段，感受野足以覆盖整枚棋子；GAP 替代大 FC，参数少、抗过拟合。
    """

    def __init__(self, num_classes: int = 15, width: float = 1.0):
        super().__init__()
        c1, c2, c3 = int(32 * width), int(64 * width), int(128 * width)
        self.features = nn.Sequential(
            conv_bn(3, c1), conv_bn(c1, c1),
            nn.MaxPool2d(2),                       # 32
            conv_bn(c1, c2), conv_bn(c2, c2),
            nn.MaxPool2d(2),                       # 16
            conv_bn(c2, c3), conv_bn(c3, c3),
            nn.MaxPool2d(2),                       # 8
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(c3, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def build_model(arch: str = "smallcnn", num_classes: int = 15, width: float = 1.0,
                pretrained: bool = False) -> nn.Module:
    if arch == "smallcnn":
        return SmallCNN(num_classes, width)
    if arch == "resnet18":
        from torchvision.models import resnet18
        m = resnet18(weights="DEFAULT" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        # 64×64 不需要 7×7 stride2 那样激进的下采样，换成 3×3 stride1
        m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        m.maxpool = nn.Identity()
        return m
    raise ValueError(f"未知 arch: {arch}")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def input_shape(model: nn.Module) -> Tuple[int, int, int]:
    return (3, 64, 64)
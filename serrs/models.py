from __future__ import annotations

import torch
from torch import nn

from .audio import LogMelFrontend


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = (nn.Identity() if stride == 1 and in_channels == out_channels else
                         OptionAShortcut(in_channels, out_channels, stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(out + self.shortcut(x))


class OptionAShortcut(nn.Module):
    """Original CIFAR ResNet option-A identity downsampling."""
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x[:, :, ::self.stride, ::self.stride]
        difference = self.out_channels - self.in_channels
        before = difference // 2
        return nn.functional.pad(x, (0, 0, 0, 0, before, difference - before))


class ResNet20(nn.Module):
    def __init__(self, mean: torch.Tensor | None = None, std: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0., 0., 0.]) if mean is None else mean)
        self.register_buffer("std", torch.tensor([1., 1., 1.]) if std is None else std)
        self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        self.stages = nn.Sequential(self._stage(16, 16, 1), self._stage(16, 32, 2), self._stage(32, 64, 2))
        self.classifier = nn.Linear(64, 10)
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight); nn.init.zeros_(module.bias)

    @staticmethod
    def _stage(in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
        return nn.Sequential(BasicBlock(in_channels, out_channels, stride),
                             BasicBlock(out_channels, out_channels), BasicBlock(out_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean[None, :, None, None]) / self.std[None, :, None, None]
        x = self.stages(self.stem(x)).mean(dim=(-2, -1))
        return self.classifier(x)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(),
            nn.MaxPool2d(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SpeechCNN(nn.Module):
    def __init__(self, frontend: LogMelFrontend | None = None):
        super().__init__()
        self.frontend = frontend or LogMelFrontend()
        self.blocks = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 64), ConvBlock(64, 128), ConvBlock(128, 128))
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(128, 12)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        features = self.blocks(self.frontend(waveform)).mean(dim=(-2, -1))
        return self.classifier(self.dropout(features))


class ESC50CRNN(nn.Module):
    def __init__(self, frontend: LogMelFrontend | None = None):
        super().__init__()
        self.frontend = frontend or LogMelFrontend()
        self.blocks = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 64), ConvBlock(64, 128))
        self.gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(256, 50)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        features = self.blocks(self.frontend(waveform)).mean(dim=2).transpose(1, 2)
        sequence, _ = self.gru(features)
        return self.classifier(self.dropout(sequence.mean(dim=1)))


def build_model(name: str, **kwargs) -> nn.Module:
    builders = {"resnet20": ResNet20, "speech_cnn": SpeechCNN, "esc50_crnn": ESC50CRNN}
    if name not in builders:
        raise ValueError(f"unknown architecture: {name}")
    return builders[name](**kwargs)


def freeze_for_inference(model: nn.Module) -> nn.Module:
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model

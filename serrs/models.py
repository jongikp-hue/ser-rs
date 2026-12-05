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
        # Same values as x[:, :, ::stride, ::stride] followed by zero channel padding, written with
        # reshape/select and concatenation: the gradient of a strided slice is an interior pad,
        # which the Neuron compiler rejects when training.
        b, c, h, w = x.shape
        s = self.stride
        x = x.reshape(b, c, h // s, s, w // s, s)[:, :, :, 0, :, 0]
        difference = self.out_channels - self.in_channels
        before = difference // 2
        zeros = x.new_zeros(b, before, h // s, w // s)
        tail = x.new_zeros(b, difference - before, h // s, w // s)
        return torch.cat([zeros, x, tail], dim=1)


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


class UnrolledGRU(nn.Module):
    """Bidirectional single-layer GRU written with matrix products and elementwise gates.

    It computes exactly the recurrence of ``nn.GRU`` (gate order r, z, n) and uses the same
    parameter names, so checkpoints of either module load into the other. The loop over time is
    unrolled when the model is compiled, which avoids the fused GRU kernel that the Neuron
    compiler does not support. Input and output are batch-first.
    """

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        for suffix in ("_l0", "_l0_reverse"):
            self.register_parameter("weight_ih" + suffix, nn.Parameter(torch.empty(3 * hidden_size, input_size)))
            self.register_parameter("weight_hh" + suffix, nn.Parameter(torch.empty(3 * hidden_size, hidden_size)))
            self.register_parameter("bias_ih" + suffix, nn.Parameter(torch.empty(3 * hidden_size)))
            self.register_parameter("bias_hh" + suffix, nn.Parameter(torch.empty(3 * hidden_size)))
        bound = hidden_size ** -0.5                      # same initialisation as nn.GRU
        for parameter in self.parameters():
            nn.init.uniform_(parameter, -bound, bound)

    def _direction(self, x: torch.Tensor, suffix: str, reverse: bool) -> torch.Tensor:
        w_hh, b_hh = getattr(self, "weight_hh" + suffix), getattr(self, "bias_hh" + suffix)
        gates_x = nn.functional.linear(x, getattr(self, "weight_ih" + suffix), getattr(self, "bias_ih" + suffix))
        h = x.new_zeros(x.shape[0], self.hidden_size)
        steps = range(x.shape[1] - 1, -1, -1) if reverse else range(x.shape[1])
        outputs = [h] * x.shape[1]
        for t in steps:
            x_r, x_z, x_n = gates_x[:, t].chunk(3, dim=1)
            h_r, h_z, h_n = nn.functional.linear(h, w_hh, b_hh).chunk(3, dim=1)
            r = torch.sigmoid(x_r + h_r)
            z = torch.sigmoid(x_z + h_z)
            n = torch.tanh(x_n + r * h_n)
            h = (1 - z) * n + z * h
            outputs[t] = h
        return torch.stack(outputs, dim=1)

    def forward(self, x: torch.Tensor):
        out = torch.cat([self._direction(x, "_l0", False), self._direction(x, "_l0_reverse", True)], dim=2)
        return out, None


class ESC50CRNN(nn.Module):
    """``recurrent="torch"`` uses nn.GRU; ``recurrent="unrolled"`` uses UnrolledGRU (for Neuron)."""

    def __init__(self, frontend: LogMelFrontend | None = None, recurrent: str = "torch"):
        super().__init__()
        self.frontend = frontend or LogMelFrontend()
        self.blocks = nn.Sequential(ConvBlock(1, 32), ConvBlock(32, 64), ConvBlock(64, 128))
        if recurrent == "torch":
            self.gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        elif recurrent == "unrolled":
            self.gru = UnrolledGRU(128, 128)
        else:
            raise ValueError(f"unknown recurrent backend: {recurrent}")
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

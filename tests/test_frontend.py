import torch

from serrs.audio import LogMelFrontend
from serrs.models import build_model


def test_conv_stft_matches_torch_stft():
    torch.manual_seed(0)
    x = 0.05 * torch.randn(3, 16000)
    a = LogMelFrontend(backend="stft")(x)
    b = LogMelFrontend(backend="conv")(x)
    assert torch.allclose(a, b, atol=1e-4)


def test_conv_frontend_loads_the_same_checkpoint():
    ref = build_model("speech_cnn", frontend=LogMelFrontend(backend="stft"))
    conv = build_model("speech_cnn", frontend=LogMelFrontend(backend="conv"))
    conv.load_state_dict(ref.state_dict())          # same keys: the DFT kernels are not saved
    assert set(ref.state_dict()) == set(conv.state_dict())

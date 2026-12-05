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


def test_unrolled_gru_matches_torch_gru():
    from serrs.models import UnrolledGRU
    torch.manual_seed(0)
    ref = torch.nn.GRU(128, 128, batch_first=True, bidirectional=True)
    mine = UnrolledGRU(128, 128)
    mine.load_state_dict(ref.state_dict())
    x = torch.randn(4, 27, 128)
    with torch.no_grad():
        assert torch.allclose(ref(x)[0], mine(x)[0], atol=1e-5)


def test_neuron_esc50_model_loads_the_same_checkpoint():
    torch.manual_seed(0)
    ref = build_model("esc50_crnn", frontend=LogMelFrontend(backend="stft")).eval()
    port = build_model("esc50_crnn", frontend=LogMelFrontend(backend="conv"), recurrent="unrolled").eval()
    port.load_state_dict(ref.state_dict())
    x = 0.05 * torch.randn(2, 16000 * 5)
    with torch.no_grad():
        assert torch.allclose(ref(x), port(x), atol=1e-3)


def test_option_a_shortcut_is_strided_slice_plus_zero_channels():
    from serrs.models import OptionAShortcut
    x = torch.randn(3, 16, 32, 32)
    ref = torch.nn.functional.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, 8, 8))
    assert torch.equal(OptionAShortcut(16, 32, 2)(x), ref)

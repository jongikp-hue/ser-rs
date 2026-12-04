"""Device selection: CPU, CUDA GPU, or AWS Trainium (Neuron) through torch-neuronx."""
from __future__ import annotations

import os

import torch


def neuron_available() -> bool:
    try:
        import torch_neuronx  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "neuron") and torch.neuron.device_count() > 0


def resolve_device(name: str = "auto") -> torch.device:
    """``auto`` picks Neuron if available, then CUDA, then CPU."""
    if name == "auto":
        if neuron_available():
            return torch.device("neuron")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "neuron" and not neuron_available():
        raise RuntimeError("Neuron device requested but torch-neuronx or a NeuronCore is not available")
    return torch.device(name)


def prepare_neuron_environment() -> None:
    """Make neuronx-cc visible to the runtime (it is started as a subprocess)."""
    extra = [p for p in ("/opt/aws/neuron/bin",) if os.path.isdir(p)]
    venv_bin = os.path.join(os.environ.get("VIRTUAL_ENV", ""), "bin")
    if os.path.isdir(venv_bin):
        extra.insert(0, venv_bin)
    os.environ["PATH"] = ":".join(extra + [os.environ.get("PATH", "")])


def compile_for(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """Neuron needs a compiled graph with static shapes; CPU/CUDA run eagerly."""
    if device.type == "neuron":
        prepare_neuron_environment()
        return torch.compile(model, backend="neuron", dynamic=False)
    return model

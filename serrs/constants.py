"""Dataset specifications used in the paper."""
from __future__ import annotations

RADIUS_RATIOS = (0.5, 1.0, 1.5)
CLASS_SELECTION_SAMPLES = 100
ALPHA = 1e-3
MAX_MAIN_SAMPLES = 100000

DATASET_SPECS = {
    "cifar10": {
        "classes": 10, "shape": (3, 32, 32), "sigmas": (0.25, 0.5, 1.0),
        "seeds": (2027, 2028, 2029), "folds": (0,), "cert_per_class": 100,
    },
    "speech_commands": {
        "classes": 12, "shape": (16000,), "sigmas": (0.00125, 0.0025, 0.005),
        "seeds": (2027, 2028, 2029), "folds": (0,), "cert_per_class": 50,
    },
    "esc50": {
        "classes": 50, "shape": (80000,), "sigmas": (0.00125, 0.0025, 0.005),
        "seeds": (2027,), "folds": (1, 2, 3, 4, 5), "cert_per_class": 2,
    },
}


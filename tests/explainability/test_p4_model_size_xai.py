import types

import torch
import torch.nn as nn

from app.explainability.config import (
    AUTO_FAST_PARAM_THRESHOLD_MILLIONS,
    resolve_xai_mode_for_model,
)
from app.ingestion.adapters.pytorch_adapter import PyTorchAdapter


class _SmallModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x):
        return self.fc(x)


class _LargeFakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 25M parameters (> default 20M threshold)
        self.weight = nn.Parameter(torch.empty(5000, 5000))

    def forward(self, x):
        return x


def test_p4_resolve_xai_mode_for_model_size():
    small = _SmallModel()
    small_adapter = PyTorchAdapter(model=small, device="cpu")
    mode_s, params_s, auto_s = resolve_xai_mode_for_model(small_adapter, "auto", threshold_millions=20.0)
    assert mode_s == "standard"
    assert auto_s is False
    assert params_s is not None and params_s < 1.0

    large = _LargeFakeModel()
    large_adapter = PyTorchAdapter(model=large, device="cpu")
    mode_l, params_l, auto_l = resolve_xai_mode_for_model(large_adapter, "auto", threshold_millions=20.0)
    assert mode_l == "fast"
    assert auto_l is True
    assert params_l == 25.0

    # Configurable threshold: if threshold=30M, 25M model stays standard
    mode_cfg, _, auto_cfg = resolve_xai_mode_for_model(large_adapter, "auto", threshold_millions=30.0)
    assert mode_cfg == "standard"
    assert auto_cfg is False

    # Explicit mode overrides auto
    mode_exp, _, auto_exp = resolve_xai_mode_for_model(large_adapter, "thorough", threshold_millions=20.0)
    assert mode_exp == "thorough"
    assert auto_exp is False


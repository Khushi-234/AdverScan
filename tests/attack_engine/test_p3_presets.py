import pytest
import torch
import torch.nn as nn

from app.attack_engine.parameter_registry import get_attack_param_specs, get_attack_preset_params
from app.ingestion.adapters.pytorch_adapter import PyTorchAdapter
from frontend.services.attack_service import execute_configured_attack


class _TinyImgNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 8 * 8, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, x):
        return self.net(x)


def test_p3_preset_definitions_preserve_standard_defaults():
    std_pgd = get_attack_preset_params("image", "pgd", "standard")
    specs = {s.name: s.default for s in get_attack_param_specs("image", "pgd") if s.default is not None}
    for k, v in specs.items():
        assert std_pgd[k] == v
    assert std_pgd["early_stop"] is False

    fast_pgd = get_attack_preset_params("image", "pgd", "fast")
    assert fast_pgd["num_steps"] == 10
    assert fast_pgd["early_stop"] is True

    thorough_pgd = get_attack_preset_params("image", "pgd", "thorough")
    assert thorough_pgd["num_steps"] == 80
    assert thorough_pgd["early_stop"] is False


def test_p3_standard_preset_numerically_identical_and_metadata_recorded():
    torch.manual_seed(0)
    m = _TinyImgNet()
    adapter = PyTorchAdapter(model=m, device="cpu")
    adapter._data_domain = "image"

    x = torch.rand(4, 3, 8, 8)
    y = torch.tensor([0, 1, 2, 0])

    torch.manual_seed(123)
    res_default = execute_configured_attack(
        model=adapter,
        attack_name="pgd",
        inputs=x,
        labels=y,
        epsilon=0.1,
        params={"num_steps": 10},
    )
    torch.manual_seed(123)
    res_std = execute_configured_attack(
        model=adapter,
        attack_name="pgd",
        inputs=x,
        labels=y,
        epsilon=0.1,
        params={"num_steps": 10},
        preset="standard",
        early_stop=False,
    )
    assert torch.allclose(res_default["adversarial_examples"], res_std["adversarial_examples"], atol=1e-6)
    assert res_default["asr_percentage"] == pytest.approx(res_std["asr_percentage"])
    assert res_std["attack_preset"] == "standard"
    assert res_std["early_stop"] is False
    meta = res_std["_attack_result_obj"].metadata
    assert meta["attack_preset"] == "standard"
    assert meta["early_stop"] is False
    assert meta["actual_parameters"]["num_steps"] == 10


def test_p3_early_stop_reduces_steps_when_all_misclassified():
    torch.manual_seed(1)
    m = _TinyImgNet()
    calls = [0]
    orig_fwd = m.forward

    def counted_fwd(x):
        calls[0] += 1
        return orig_fwd(x)

    m.forward = counted_fwd
    adapter = PyTorchAdapter(model=m, device="cpu")
    adapter._data_domain = "image"

    x = torch.rand(4, 3, 8, 8)
    # Wrong labels so model already misclassifies all 4 samples immediately
    with torch.no_grad():
        preds = orig_fwd(x).argmax(dim=-1)
    wrong_labels = (preds + 1) % 3

    calls[0] = 0
    execute_configured_attack(
        model=adapter,
        attack_name="pgd",
        inputs=x,
        labels=wrong_labels,
        epsilon=0.1,
        params={"num_steps": 10, "random_start": False},
        early_stop=False,
    )
    calls_no_es = calls[0]

    calls[0] = 0
    res_es = execute_configured_attack(
        model=adapter,
        attack_name="pgd",
        inputs=x,
        labels=wrong_labels,
        epsilon=0.1,
        params={"num_steps": 10, "random_start": False},
        preset="fast",
        early_stop=True,
    )
    calls_es = calls[0]
    assert calls_es < calls_no_es
    assert res_es["attack_preset"] == "fast"
    assert res_es["early_stop"] is True


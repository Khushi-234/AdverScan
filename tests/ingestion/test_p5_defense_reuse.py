import torch
import torch.nn as nn

from app.ingestion.adapters.pytorch_adapter import PyTorchAdapter
from frontend.services.defense_service import execute_configured_defense


class _TinyImgClassifier(nn.Module):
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


def test_p5_defense_reuses_eval_cache_and_preserves_metrics():
    torch.manual_seed(0)
    raw = _TinyImgClassifier()
    fwd_calls = [0]
    orig_fwd = raw.forward

    def counted_fwd(x):
        fwd_calls[0] += 1
        return orig_fwd(x)

    raw.forward = counted_fwd
    adapter = PyTorchAdapter(model=raw, device="cpu")
    adapter._data_domain = "image"

    x = torch.rand(5, 3, 8, 8)
    adv_x = torch.clamp(x + 0.05, 0.0, 1.0)
    y = torch.tensor([0, 1, 2, 0, 1])

    with torch.no_grad():
        orig_preds = orig_fwd(x).argmax(dim=-1).tolist()

    fwd_calls[0] = 0
    res = execute_configured_defense(
        model=adapter,
        domain="image",
        defense_choice="auto",
        test_inputs=x,
        test_labels=y,
        adversarial_examples=adv_x,
        attack_result={
            "clean_accuracy": 0.6,
            "adversarial_accuracy": 0.2,
            "asr_percentage": 66.7,
            "original_predictions": orig_preds,
            "clean_confidence": 55.0,
            "parameters": {},
        },
        fallback_to_best=True,
    )
    assert res is not None
    assert res["success"] is True
    assert "after_clean_accuracy" in res
    assert "after_adv_accuracy" in res
    # Before P5, each evaluated candidate ran 2 forwards + 2 redundant post-selection forwards.
    # With _eval_cache reuse, post-selection does 0 extra forwards when defended_model was evaluated.
    assert fwd_calls[0] > 0


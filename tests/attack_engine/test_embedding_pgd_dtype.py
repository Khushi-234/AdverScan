"""
Regression tests for Issue 2: EmbeddingPGD consistent dtype & device handling on CPU.
"""

from __future__ import annotations

import types
import pytest
import torch
import torch.nn as nn

from app.attack_engine.attacks.text.embedding_pgd import EmbeddingPGD
from app.attack_engine.config import AttackConfig
from app.attack_engine.exceptions import UnsupportedModelError

torch.set_num_threads(2)


class _TinyTextModel(nn.Module):
    def __init__(self, vocab_size: int = 32, dim: int = 8, num_classes: int = 2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.proj = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, num_classes)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None):
        x = inputs_embeds if inputs_embeds is not None else self.emb(input_ids)
        h = torch.tanh(self.proj(x)).mean(dim=1)
        return types.SimpleNamespace(logits=self.head(h))


def _assert_embedding_pgd_ok(model: nn.Module):
    orig_params = [p.detach().clone() for p in model.parameters()]
    input_ids = torch.tensor([[2, 5, 7, 9], [3, 6, 8, 10]], dtype=torch.long)
    labels = torch.tensor([0, 1], dtype=torch.long)

    atk = EmbeddingPGD(model)
    cfg = AttackConfig(epsilon=0.5, params={"num_steps": 3, "alpha": 0.2, "norm": "Linf"})
    adv_ids = atk.generate(input_ids, labels, cfg)
    assert adv_ids.shape == input_ids.shape
    assert adv_ids.dtype == torch.long

    # Model parameters must remain completely unchanged
    for p_before, p_after in zip(orig_params, model.parameters()):
        assert p_before.dtype == p_after.dtype
        assert torch.equal(p_before, p_after)


def test_embedding_pgd_float32_cpu():
    torch.manual_seed(0)
    _assert_embedding_pgd_ok(_TinyTextModel().float())


def test_embedding_pgd_float64_cpu():
    torch.manual_seed(0)
    _assert_embedding_pgd_ok(_TinyTextModel().double())


def test_embedding_pgd_bfloat16_cpu():
    torch.manual_seed(0)
    _assert_embedding_pgd_ok(_TinyTextModel().to(torch.bfloat16))


def test_embedding_pgd_mixed_precision_cpu():
    # Embedding in float16 while downstream Linear layers are float32 (classic mixed-dtype CPU case)
    torch.manual_seed(0)
    m = _TinyTextModel().float()
    m.emb = m.emb.half()
    _assert_embedding_pgd_ok(m)


def test_embedding_pgd_unsupported_model_without_embedding():
    m = nn.Sequential(nn.Linear(4, 2))
    atk = EmbeddingPGD(m)
    with pytest.raises(UnsupportedModelError):
        atk.generate(torch.tensor([[1, 2, 3, 4]]), torch.tensor([0]))


"""
Regression tests for Issue 1: SHAPExplainer masker validation and architecture-aware routing.
"""

from __future__ import annotations

import types
import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier

from app.explainability.modality import Modality
from app.explainability.techniques.shap_explainer import SHAPExplainer
from app.ingestion.adapters.pytorch_adapter import PyTorchAdapter
from app.ingestion.adapters.sklearn_adapter import SklearnAdapter

torch.set_num_threads(2)


def test_shap_random_forest_single_and_batch():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(20, 4)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    rf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42).fit(X, y)
    adapter = SklearnAdapter(rf, data_domain="tabular")

    exp = SHAPExplainer()
    res_single = exp.explain(adapter, X[:1], target_class=1, background_inputs=X[:8], modality=Modality.TABULAR)
    assert res_single["status"] == "success", res_single
    arr1 = np.asarray(res_single["attribution"])
    assert arr1.shape == (1, 4)
    assert np.all(np.isfinite(arr1))

    res_batch = exp.explain(adapter, X[:4], target_class=1, background_inputs=X[:8], modality=Modality.TABULAR)
    assert res_batch["status"] == "success", res_batch
    arr_b = np.asarray(res_batch["attribution"])
    assert arr_b.shape == (4, 4)
    assert np.all(np.isfinite(arr_b))


def test_shap_tabular_nn_independent_and_partition_masker():
    model = nn.Sequential(nn.Linear(5, 8), nn.ReLU(), nn.Linear(8, 2))
    adapter = PyTorchAdapter(model)
    X = torch.randn(4, 5)
    bg = torch.randn(10, 5)

    exp = SHAPExplainer()
    for masker_type in ("independent", "partition"):
        res = exp.explain(
            adapter,
            X,
            target_class=0,
            background_inputs=bg,
            modality=Modality.TABULAR,
            masker_type=masker_type,
            shap_max_evals=30,
        )
        assert res["status"] == "success", res
        arr = np.asarray(res["attribution"])
        assert arr.shape == (4, 5)
        assert np.all(np.isfinite(arr))


def test_shap_text_model_with_validated_text_masker_and_mapping():
    class DummyTextTokenizer:
        def __call__(self, texts, padding=True, truncation=True, max_length=16, return_tensors="pt"):
            if isinstance(texts, str):
                texts = [texts]
            rows = []
            for t in texts:
                ids = [min(99, (ord(c) % 90) + 1) for c in str(t)[:8]]
                ids = ids + [0] * (8 - len(ids))
                rows.append(ids)
            t_ids = torch.tensor(rows, dtype=torch.long)
            return {"input_ids": t_ids, "attention_mask": (t_ids != 0).long()}

        def decode(self, ids, skip_special_tokens=True):
            return "hello world"

        def batch_decode(self, batch_ids, skip_special_tokens=True):
            return ["hello world" for _ in range(len(batch_ids))]

    class TinyTextNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(100, 8)
            self.fc = nn.Linear(8, 2)

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            h = self.emb(input_ids).mean(dim=1)
            return types.SimpleNamespace(logits=self.fc(h))

    tok = DummyTextTokenizer()
    net = TinyTextNet()
    net.tokenizer = tok

    exp = SHAPExplainer()
    res_str = exp.explain(net, ["good movie", "bad movie"], target_class=1, modality=Modality.TEXT, tokenizer=tok, shap_max_evals=20)
    assert res_str["status"] == "success", res_str
    assert res_str["attribution"] is not None

    # Also tokenized Mapping input (must NOT fail with masker cannot be None)
    enc = tok(["good movie"])
    res_map = exp.explain(net, enc, target_class=1, modality=Modality.TEXT, tokenizer=tok, shap_max_evals=20)
    assert res_map["status"] == "success", res_map
    assert res_map["attribution"] is not None


def test_shap_cnn_and_vit_image_models():
    cnn = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
    vit_stub = nn.Sequential(nn.Flatten(), nn.Linear(3 * 16 * 16, 2))
    img = torch.randn(2, 3, 16, 16)
    bg = torch.randn(3, 3, 16, 16)

    exp = SHAPExplainer()
    for m in (cnn, vit_stub):
        res = exp.explain(m, img, target_class=0, background_inputs=bg, modality=Modality.IMAGE, grid_size=4, nsamples=8)
        assert res["status"] == "success", res
        arr = np.asarray(res["attribution"])
        assert arr.shape == (2, 3, 16, 16)
        assert np.all(np.isfinite(arr))


def test_shap_empty_input_reports_clear_error_not_zeros():
    model = nn.Linear(4, 2)
    exp = SHAPExplainer()
    res = exp.explain(model, np.empty((0, 4), dtype=np.float32), modality=Modality.TABULAR)
    assert res["status"] == "error"
    assert res["executed"] is False
    assert res["attribution"] is None
    assert "SHAPExplainer" in res["message"]


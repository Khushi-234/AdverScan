import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from app.evaluation.dataset_loader.text_loader import HFTextDatasetLoader
from app.evaluation.dataset_loader.vision_loader import HFVisionDatasetLoader
from app.ingestion.adapters.huggingface_adapter import HuggingFaceAdapter
from app.ingestion.adapters.pytorch_adapter import PyTorchAdapter
from frontend.services import ingestion_service
from frontend.services.attack_service import execute_configured_attack


class _TinyConvNet(nn.Module):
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


class _TinyDictHFModel(nn.Module):
    def __init__(self, fail_above_batch: int = 0):
        super().__init__()
        self.proj = nn.Linear(6, 2)
        self.fail_above_batch = fail_above_batch

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        bs = input_ids.shape[0]
        if self.fail_above_batch and bs > self.fail_above_batch:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        x = input_ids.float()
        if attention_mask is not None:
            x = x * attention_mask.float()
        logits = self.proj(x)
        return types.SimpleNamespace(logits=logits)


class _OOMPyTorchModel(nn.Module):
    def __init__(self, fail_above_batch: int = 0):
        super().__init__()
        self.linear = nn.Linear(4, 2)
        self.fail_above_batch = fail_above_batch

    def forward(self, x):
        if self.fail_above_batch and x.shape[0] > self.fail_above_batch:
            raise RuntimeError("CUDA out of memory")
        return self.linear(x)


def test_model_ingestion_cache_hit_and_force_refresh(monkeypatch):
    ingestion_service.clear_model_ingestion_cache()
    model = _TinyConvNet()
    adapter = PyTorchAdapter(model=model, device="cpu")
    adapter._data_domain = "image"

    fake_ingestion = types.SimpleNamespace(
        adapter=adapter,
        raw_model=model,
        metadata=types.SimpleNamespace(
            framework="pytorch",
            model_name="tiny-cnn",
            model_architecture="TinyConvNet",
            architecture="TinyConvNet",
            task_type="classification",
            processor_name=None,
            dataset_name=None,
            input_shape=[1, 3, 8, 8],
            num_classes=3,
            data_domain="image",
            num_parameters=100,
        ),
        telemetry={"framework": "pytorch", "data_domain": "image"},
        capabilities={},
    )

    ingest_mock = MagicMock(return_value=fake_ingestion)
    monkeypatch.setattr(ingestion_service, "ingest_model", ingest_mock)
    monkeypatch.setattr(ingestion_service, "clear_hf_repo_cache", lambda *a, **k: None)

    synth_data = (torch.randn(4, 3, 8, 8), torch.tensor([0, 1, 2, 0]))

    res1 = ingestion_service.load_model_and_dataset(
        model_identifier="fake/tiny-cnn",
        data_domain="image",
        sample_size=4,
        force_refresh=False,
        dataset_data=synth_data,
    )
    res2 = ingestion_service.load_model_and_dataset(
        model_identifier="fake/tiny-cnn",
        data_domain="image",
        sample_size=4,
        force_refresh=False,
        dataset_data=synth_data,
    )
    assert ingest_mock.call_count == 1
    assert res1["adapter"] is res2["adapter"]

    ingestion_service.load_model_and_dataset(
        model_identifier="fake/tiny-cnn",
        data_domain="image",
        sample_size=4,
        force_refresh=True,
        dataset_data=synth_data,
    )
    assert ingest_mock.call_count == 2
    ingestion_service.clear_model_ingestion_cache()


def test_vision_loader_streaming_and_batch_caching(monkeypatch):
    HFVisionDatasetLoader._VISION_BATCH_CACHE.clear()
    rows = [
        {"image": Image.new("RGB", (8, 8), color=(i * 20, 10, 10)), "label": i % 2}
        for i in range(6)
    ]

    load_calls = []

    def fake_load_dataset(name, *args, split=None, streaming=False, **kwargs):
        load_calls.append({"name": name, "split": split, "streaming": streaming})
        return iter(rows)

    proc_calls = [0]

    def fake_processor(images, return_tensors="pt"):
        proc_calls[0] += 1
        tensors = torch.stack([torch.zeros(3, 8, 8) for _ in images])
        return {"pixel_values": tensors}

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    monkeypatch.setattr("app.evaluation.dataset_loader.load_dataset", fake_load_dataset)
    monkeypatch.setattr("app.evaluation.dataset_loader.vision_loader.load_dataset", fake_load_dataset)
    monkeypatch.setattr(
        "transformers.AutoImageProcessor.from_pretrained",
        lambda *a, **k: fake_processor,
    )

    loader1 = HFVisionDatasetLoader(
        dataset_name="fake/vision",
        processor_name="fake/model",
        split="test[:4]",
        batch_size=2,
    )
    assert load_calls[0]["streaming"] is True
    assert load_calls[0]["split"] == "test"

    batches_a = list(loader1.iterate_batches())
    assert sum(b[0].shape[0] for b in batches_a) == 4
    first_proc_count = proc_calls[0]
    assert first_proc_count == 2

    # Second iteration on same loader should not invoke processor again
    batches_b = list(loader1.iterate_batches())
    assert proc_calls[0] == first_proc_count
    assert len(batches_b) == len(batches_a)

    # Fresh loader with same dataset/split/batch_size/processor_name hits module cache
    loader2 = HFVisionDatasetLoader(
        dataset_name="fake/vision",
        processor_name="fake/model",
        split="test[:4]",
        batch_size=2,
    )
    batches_c = list(loader2.iterate_batches())
    assert proc_calls[0] == first_proc_count
    assert torch.equal(batches_c[0][0], batches_a[0][0])
    HFVisionDatasetLoader._VISION_BATCH_CACHE.clear()


def test_text_loader_streaming_and_batch_caching(monkeypatch):
    HFTextDatasetLoader._TEXT_BATCH_CACHE.clear()
    rows = [{"sentence": f"sample text {i}", "label": i % 2} for i in range(6)]

    load_calls = []

    def fake_load_dataset(name, *args, split=None, streaming=False, **kwargs):
        load_calls.append({"name": name, "split": split, "streaming": streaming})
        return iter(rows)

    tok_calls = [0]

    class _FakeTokenizer:
        def __call__(self, texts, padding=True, truncation=True, max_length=128, return_tensors="pt"):
            tok_calls[0] += 1
            n = len(texts)
            return {
                "input_ids": torch.ones((n, 6), dtype=torch.long),
                "attention_mask": torch.ones((n, 6), dtype=torch.long),
            }

    monkeypatch.setattr("datasets.load_dataset", fake_load_dataset)
    monkeypatch.setattr("app.evaluation.dataset_loader.load_dataset", fake_load_dataset)
    monkeypatch.setattr("app.evaluation.dataset_loader.text_loader.load_dataset", fake_load_dataset)
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *a, **k: _FakeTokenizer(),
    )

    loader1 = HFTextDatasetLoader(
        dataset_name="fake/text",
        tokenizer_name="fake/text-model",
        split="test[:4]",
        batch_size=2,
    )
    assert load_calls[0]["streaming"] is True
    assert load_calls[0]["split"] == "test"

    batches_a = list(loader1.iterate_batches())
    assert sum(b[0]["input_ids"].shape[0] for b in batches_a) == 4
    first_tok_count = tok_calls[0]
    assert first_tok_count == 2

    # Second iteration hits instance cache
    batches_b = list(loader1.iterate_batches())
    assert tok_calls[0] == first_tok_count
    assert len(batches_b) == len(batches_a)

    # Fresh loader hits module cache
    loader2 = HFTextDatasetLoader(
        dataset_name="fake/text",
        tokenizer_name="fake/text-model",
        split="test[:4]",
        batch_size=2,
    )
    batches_c = list(loader2.iterate_batches())
    assert tok_calls[0] == first_tok_count
    assert torch.equal(batches_c[0][0]["input_ids"], batches_a[0][0]["input_ids"])
    HFTextDatasetLoader._TEXT_BATCH_CACHE.clear()


def test_predict_batch_oom_fallback_and_equivalence():
    torch.manual_seed(0)
    # 1. PyTorchAdapter
    base_pt = _OOMPyTorchModel(fail_above_batch=0)
    oom_pt = _OOMPyTorchModel(fail_above_batch=1)
    oom_pt.load_state_dict(base_pt.state_dict())

    adapter_ref = PyTorchAdapter(model=base_pt, device="cpu")
    adapter_oom = PyTorchAdapter(model=oom_pt, device="cpu")

    x = torch.randn(5, 4)
    expected = adapter_ref.predict(x)
    actual_batched = adapter_ref.predict_batch(x, batch_size=2)
    actual_oom = adapter_oom.predict_batch(x, batch_size=4)

    assert torch.allclose(actual_batched, expected, atol=1e-6)
    assert torch.allclose(actual_oom, expected, atol=1e-6)

    # 2. HuggingFaceAdapter with dict inputs
    base_hf = _TinyDictHFModel(fail_above_batch=0)
    oom_hf = _TinyDictHFModel(fail_above_batch=1)
    oom_hf.load_state_dict(base_hf.state_dict())

    hf_ref = HuggingFaceAdapter(model=base_hf, device="cpu")
    hf_oom = HuggingFaceAdapter(model=oom_hf, device="cpu")

    dict_in = {
        "input_ids": torch.randint(0, 10, (5, 6)),
        "attention_mask": torch.ones((5, 6), dtype=torch.long),
    }
    expected_hf = hf_ref.predict(dict_in)
    actual_hf_batched = hf_ref.predict_batch(dict_in, batch_size=2)
    actual_hf_oom = hf_oom.predict_batch(dict_in, batch_size=4)

    assert torch.allclose(actual_hf_batched, expected_hf, atol=1e-6)
    assert torch.allclose(actual_hf_oom, expected_hf, atol=1e-6)


def test_attack_results_unchanged_before_and_after_caching():
    torch.manual_seed(42)
    model = _TinyConvNet()
    adapter = PyTorchAdapter(model=model, device="cpu")
    adapter._data_domain = "image"

    x = torch.rand(6, 3, 8, 8)
    y = torch.tensor([0, 1, 2, 0, 1, 2])

    res1 = execute_configured_attack(
        model=adapter,
        attack_name="FGSM",
        inputs=x,
        labels=y,
        epsilon=0.1,
    )
    res2 = execute_configured_attack(
        model=adapter,
        attack_name="FGSM",
        inputs=x,
        labels=y,
        epsilon=0.1,
    )
    assert res1["clean_accuracy"] == pytest.approx(res2["clean_accuracy"])
    assert res1["adversarial_accuracy"] == pytest.approx(res2["adversarial_accuracy"])
    assert res1["asr_percentage"] == pytest.approx(res2["asr_percentage"])
    assert torch.allclose(res1["adversarial_examples"], res2["adversarial_examples"], atol=1e-6)

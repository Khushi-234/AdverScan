"""
Unit tests for the 4 matrix failure groups (G1-G4) and EXTRA label-alignment check.
"""

from __future__ import annotations

import builtins
import io
import json
import types
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from app.evaluation.dataset_loader.text_loader import HFTextDatasetLoader
from app.evaluation.dataset_loader.timeseries_loader import TimeSeriesDatasetLoader
from app.ingestion.adapters.huggingface_adapter import HuggingFaceAdapter
from app.ingestion.adapters.keras_adapter import KerasAdapter
from app.ingestion.exceptions import (
    ErrorCategory,
    MissingDependencyError,
    ModelValidationError,
)
from app.ingestion.loader.sklearn_loader import SklearnLoader
from app.ingestion.metadata.model_metadata import ModelMetadata
from app.ingestion.processors.text_processor import TextProcessor
from app.ingestion.utils.model_utils import detect_model_domain
from app.ingestion.validation.validator import ModelValidator
from frontend.services.ingestion_service import _check_dataset_label_alignment


# ---------------------------------------------------------------------------
# G1: Validator & detect_model_domain whole-token / leaf-name matching
# ---------------------------------------------------------------------------
def test_g1_validator_allows_vityavitalich_text_model_and_rejects_actual_vit():
    meta_ok = ModelMetadata.from_dict(
        {
            "model_id": "VityaVitalich/bert-tiny-sst2",
            "framework": "huggingface",
            "data_domain": "text",
            "task_type": "classification",
            "processor_name": "VityaVitalich/bert-tiny-sst2",
        }
    )
    assert ModelValidator.validate_configuration(meta_ok) is True

    meta_bad = ModelMetadata.from_dict(
        {
            "model_id": "google/vit-base-patch16-224",
            "framework": "huggingface",
            "data_domain": "text",
            "task_type": "classification",
            "processor_name": "google/vit-base-patch16-224",
        }
    )
    with pytest.raises(ModelValidationError, match="Incompatible processor"):
        ModelValidator.validate_configuration(meta_bad)


def test_g1_detect_model_domain_ignores_owner_substring_vit(tmp_path):
    # Even without HF config, owner "vityavitalich" must not trigger "vit" -> image
    assert detect_model_domain("vityavitalich/custom-classifier") == "unknown"
    # With processor_name whose owner has "vit", text token in leaf wins
    assert (
        detect_model_domain(
            "vityavitalich/custom-model",
            processor_name="vityavitalich/my-text-model",
        )
        == "text"
    )


# ---------------------------------------------------------------------------
# G2: SklearnLoader MISSING_DEPENDENCY & no pickle fallback for joblib
# ---------------------------------------------------------------------------
def test_g2_sklearn_loader_module_not_found_raises_missing_dependency_with_cause(tmp_path):
    model_file = tmp_path / "model.joblib"
    # Write zlib-compressed bytes (like joblib) so _is_joblib_or_compressed is True
    model_file.write_bytes(zlib.compress(b"dummy joblib payload"))

    loader = SklearnLoader()
    orig_exc = ModuleNotFoundError("No module named 'imblearn'", name="imblearn")

    with patch("joblib.load", side_effect=orig_exc):
        with pytest.raises(MissingDependencyError) as exc_info:
            loader.load(model_file, unsafe_allow_pickle=True)

    err = exc_info.value
    assert err.category == ErrorCategory.MISSING_DEPENDENCY
    assert "imblearn" in str(err)
    assert "pip install imbalanced-learn" in str(err)
    assert err.__cause__ is orig_exc


def test_g2_sklearn_loader_never_falls_back_to_pickle_for_compressed_when_joblib_missing(tmp_path):
    model_file = tmp_path / "compressed.pkl"
    model_file.write_bytes(zlib.compress(b"not plain pickle"))

    loader = SklearnLoader()
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "joblib":
            raise ImportError("No module named 'joblib'")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fake_import):
        with pytest.raises(MissingDependencyError) as exc_info:
            loader.load(model_file, unsafe_allow_pickle=True)

    assert exc_info.value.category == ErrorCategory.MISSING_DEPENDENCY
    assert "pip install joblib" in str(exc_info.value)


# ---------------------------------------------------------------------------
# G3: UCR headerless TSV, label mapping, canonical layout & KerasAdapter permute/validate
# ---------------------------------------------------------------------------
def test_g3_ucr_headerless_501_col_tsv_and_keras_adapter_layout_validation(tmp_path):
    # Create a headerless 501-col UCR TSV: col 0 is -1 or 1, cols 1..500 are series values
    rows = []
    for idx in range(4):
        lbl = -1 if idx % 2 == 0 else 1
        vals = [str(lbl)] + [f"{0.01 * (j + idx):.4f}" for j in range(500)]
        rows.append("\t".join(vals))
    tsv_path = tmp_path / "FordA_TEST.tsv"
    tsv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    loader = TimeSeriesDatasetLoader(inputs=str(tsv_path), batch_size=4)
    assert loader.inputs.shape == (4, 1, 500)  # canonical [batch, channels, steps]
    assert loader.targets.tolist() == [0, 1, 0, 1]  # -1 -> 0, 1 -> 1
    assert loader.label_mapping == {-1.0: 0, 1.0: 1}

    # Dummy Keras-like model expecting channels-last (None, 500, 1)
    seen_shapes = []

    class DummyKerasTSModel:
        input_shape = (None, 500, 1)

        def predict(self, x, verbose=0):
            seen_shapes.append(x.shape)
            return np.zeros((x.shape[0], 2), dtype=np.float32)

    adapter = KerasAdapter(DummyKerasTSModel(), data_domain="time-series")
    out = adapter.predict(loader.inputs)
    assert seen_shapes == [(4, 500, 1)]
    assert out.shape == (4, 2)

    # Mismatch: model expects 500 steps, dataset has 501 steps
    bad_inputs = torch.zeros((2, 1, 501), dtype=torch.float32)
    with pytest.raises(ValueError, match="model expects 500 steps, dataset has 501"):
        adapter.predict(bad_inputs)


# ---------------------------------------------------------------------------
# G4: Text normalization (np.ndarray, tuple, pd.Series, list[dict]) & sms/sentence cols
# ---------------------------------------------------------------------------
def test_g4_text_normalization_ndarray_tuple_series_dicts_and_columns():
    calls = []

    class DummyTokenizer:
        def __call__(self, texts, **kwargs):
            calls.append(list(texts))
            n = len(texts)
            return {
                "input_ids": torch.ones((n, 4), dtype=torch.long),
                "attention_mask": torch.ones((n, 4), dtype=torch.long),
            }

    class DummyHFModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 2)

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            return types.SimpleNamespace(logits=torch.zeros((input_ids.shape[0], 2)))

    proc = TextProcessor(tokenizer=DummyTokenizer())
    adapter = HuggingFaceAdapter(DummyHFModel(), processor=proc, data_domain="text")

    # 1. numpy array of strings
    out_np = adapter.predict(np.array(["hello world", "spam message"]))
    assert out_np.shape == (2, 2)

    # 2. tuple of strings
    out_tup = adapter.predict(("one", "two"))
    assert out_tup.shape == (2, 2)

    # 3. pandas Series
    out_ser = adapter.predict(pd.Series(["alpha", "beta"]))
    assert out_ser.shape == (2, 2)

    # 4. list of dicts with 'sms' / 'sentence'
    out_dicts = adapter.predict([{"sms": "free prize"}, {"sentence": "good movie"}])
    assert out_dicts.shape == (2, 2)

    assert calls == [
        ["hello world", "spam message"],
        ["one", "two"],
        ["alpha", "beta"],
        ["free prize", "good movie"],
    ]

    # Verify HFTextDatasetLoader recognizes both 'sms' and 'sentence'
    assert "sms" in HFTextDatasetLoader.TEXT_CANDIDATES
    assert "sentence" in HFTextDatasetLoader.TEXT_CANDIDATES


# ---------------------------------------------------------------------------
# EXTRA: Label alignment accuracy check (< chance -> warning, non-blocking)
# ---------------------------------------------------------------------------
def test_extra_label_alignment_warns_below_chance():
    class InvertedBinaryAdapter:
        def predict(self, x):
            n = len(x)
            # Always predicts class 0 with high logit
            return torch.tensor([[10.0, 0.0]] * n, dtype=torch.float32)

    x = torch.zeros((10, 4))
    y = torch.ones((10,), dtype=torch.long)  # all class 1 -> 0% accuracy < 50% chance
    acc, warn = _check_dataset_label_alignment(
        adapter=InvertedBinaryAdapter(),
        loader=None,
        test_inputs=x,
        test_labels=y,
        num_classes=2,
        max_samples=100,
    )
    assert acc == 0.0
    assert warn is not None
    assert "labels may not match the model's class order" in warn

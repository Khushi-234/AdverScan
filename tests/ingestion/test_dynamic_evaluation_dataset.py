"""
Tests for Step 2 dynamic evaluation dataset input:
1. Existing Hugging Face identifier (e.g. base/gtsrb)
2. Direct external CSV/TSV URL
3. Local CSV upload & Step 2 UI controls
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from sklearn.tree import DecisionTreeClassifier

from app.ingestion.adapters.sklearn_adapter import SklearnAdapter
from app.ingestion.exceptions import DatasetFormatError
from app.ingestion.metadata.model_metadata import ModelMetadata
from frontend.services.ingestion_service import _URL_DATASET_CACHE, attach_dataset_to_assessment


def _make_active_tabular_assessment():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(10, 4)).astype(np.float32)
    y = rng.integers(0, 2, size=10)
    clf = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
    adapter = SklearnAdapter(clf, data_domain="tabular")
    meta = ModelMetadata(
        model_id="test-tree",
        model_name="test-tree",
        data_domain="tabular",
        framework="sklearn",
        num_classes=2,
    )
    return {
        "model_identifier": "test-tree",
        "adapter": adapter,
        "raw_model": clf,
        "metadata": meta,
        "domain": "tabular",
        "dataset_status": "DATASET_PENDING",
        "dataset_resolved": False,
        "test_inputs": None,
        "test_labels": None,
        "sample_size": 5,
    }, X, y


def test_hf_identifier_base_gtsrb_preserved():
    mock_adapter = MagicMock()
    mock_adapter.predict.return_value = torch.zeros((1, 43))
    active_data = {
        "model_identifier": "bazyl/gtsrb-model",
        "adapter": mock_adapter,
        "raw_model": mock_adapter,
        "metadata": ModelMetadata(
            model_id="bazyl/gtsrb-model",
            model_name="gtsrb",
            data_domain="image",
            framework="huggingface",
            num_classes=43,
        ),
        "domain": "image",
        "sample_size": 4,
    }

    fake_loader = MagicMock()
    fake_loader.__len__.return_value = 100
    fake_loader.iterate_batches.return_value = iter(
        [(torch.zeros((4, 3, 224, 224)), torch.zeros((4,), dtype=torch.long), [0, 0, 0, 0])]
    )

    with patch("frontend.services.ingestion_service.get_dataset_loader", return_value=fake_loader) as mock_get:
        updated = attach_dataset_to_assessment(active_data, dataset_name="base/gtsrb", sample_size=4)

    mock_get.assert_called_once()
    assert mock_get.call_args.kwargs["dataset_name"] == "base/gtsrb"
    assert updated["dataset_status"] == "DATASET_READY"
    assert updated["dataset_resolved"] is True
    assert updated["dataset_name"] == "base/gtsrb"


def test_external_csv_and_tsv_url_download_cached_and_validated():
    active_data, X, y = _make_active_tabular_assessment()
    csv_lines = ["f0,f1,f2,f3,target"]
    for i in range(6):
        csv_lines.append(f"{X[i,0]:.4f},{X[i,1]:.4f},{X[i,2]:.4f},{X[i,3]:.4f},{int(y[i])}")
    csv_bytes = ("\n".join(csv_lines) + "\n").encode("utf-8")

    url = "https://example.com/datasets/eval_sample.csv"
    _URL_DATASET_CACHE.pop(url, None)

    mock_resp = MagicMock()
    mock_resp.read.return_value = csv_bytes
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        updated1 = attach_dataset_to_assessment(active_data, dataset_name=url, sample_size=5)
        updated2 = attach_dataset_to_assessment(active_data, dataset_name=url, sample_size=5)

    # Cached across reruns: urlopen called only once
    assert mock_open.call_count == 1
    assert updated1["dataset_status"] == "DATASET_READY"
    assert updated1["dataset_resolved"] is True
    assert updated1["test_inputs"].shape == (5, 4)
    assert updated2["test_inputs"].shape == (5, 4)


def test_local_csv_upload_and_validation_failure(tmp_path: Path):
    active_data, X, y = _make_active_tabular_assessment()
    good_csv = tmp_path / "uploaded_eval.csv"
    lines = ["f0,f1,f2,f3,target"]
    for i in range(8):
        lines.append(f"{X[i,0]:.4f},{X[i,1]:.4f},{X[i,2]:.4f},{X[i,3]:.4f},{int(y[i])}")
    good_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    updated = attach_dataset_to_assessment(active_data, dataset_name=str(good_csv), sample_size=6)
    assert updated["dataset_status"] == "DATASET_READY"
    assert updated["dataset_resolved"] is True
    assert updated["test_inputs"].shape == (6, 4)

    # Incompatible CSV (wrong feature count: 2 instead of 4) must fail validation
    bad_csv = tmp_path / "wrong_cols.csv"
    bad_csv.write_text("a,b,target\n1.0,2.0,0\n3.0,4.0,1\n", encoding="utf-8")
    with pytest.raises(DatasetFormatError, match="Feature dimension mismatch|incompatible"):
        attach_dataset_to_assessment(active_data, dataset_name=str(bad_csv), sample_size=2)


def test_step2_ui_renders_uploader_and_url_input():
    from streamlit.testing.v1 import AppTest

    active_data, _, _ = _make_active_tabular_assessment()
    app_path = str(Path(__file__).resolve().parents[2] / "frontend" / "streamlit_app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    at.session_state["is_assessment_active"] = True
    at.session_state["_active_assessment_data"] = active_data
    at.session_state["_active_adapter"] = active_data["adapter"]
    at.session_state["_active_model"] = active_data["adapter"]
    at.session_state["workflow_stage"] = "attack_config"
    at.run()

    assert len(at.exception) == 0
    assert any(t.key == "attack_page_dataset_input" for t in at.text_input)
    assert any(b.key == "attack_page_load_ds_btn" for b in at.button)
    assert any("upload" in str(el.key or "").lower() for el in at.get("file_uploader"))


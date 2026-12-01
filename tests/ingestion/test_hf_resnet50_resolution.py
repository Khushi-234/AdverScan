"""
Regression tests for Hugging Face PyTorch checkpoint resolution
(e.g. ThomasHeim/resnet50-finetuned-cifar10-classification).
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from app.ingestion.loader.pytorch_loader import PyTorchLoader
from app.ingestion.pipeline import ingest_model

torch.set_num_threads(2)


def test_pytorch_hf_repo_resolution_downloads_artifact_and_loads_resnet50_head(tmp_path: Path):
    import torchvision.models as tvm

    # Build a ResNet-50 state_dict with Dropout + Linear head (fc.1.weight) and README.md base_model list
    model = tvm.resnet50(weights=None)
    model.fc = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.fc.in_features, 10))
    ckpt_path = tmp_path / "resnet50_cifar10_anti_overfitting.pth"
    torch.save(model.state_dict(), ckpt_path)
    readme_path = tmp_path / "README.md"
    readme_path.write_text("---\nbase_model:\n- microsoft/resnet-50\npipeline_tag: image-classification\n---\n", encoding="utf-8")

    fake_hf_info = {
        "framework": "pytorch",
        "domain": "image",
        "repo_type": "model",
        "is_model_repo": True,
        "files": ["README.md", "resnet50_cifar10_anti_overfitting.pth"],
        "model_file": "resnet50_cifar10_anti_overfitting.pth",
        "rejection_reason": None,
        "error": None,
    }

    def _fake_download(repo_id, filename, **kwargs):
        if filename == "README.md":
            return str(readme_path)
        return str(ckpt_path)

    with patch("app.ingestion.utils.model_utils.detect_hf_repo_info", return_value=fake_hf_info), \
         patch("huggingface_hub.hf_hub_download", side_effect=_fake_download):
        res = ingest_model(
            model_path="ThomasHeim/resnet50-finetuned-cifar10-classification",
            data_domain="image",
        )

    assert res.acceptance_level in ("ACCEPTED_FULL", "ACCEPTED_LIMITED")
    assert res.metadata.data_domain == "image"
    out = res.adapter.predict(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 10)
    assert torch.isfinite(out).all()


def test_live_hf_thomasheim_resnet50_if_cached_or_enabled():
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(
            "ThomasHeim/resnet50-finetuned-cifar10-classification",
            "resnet50_cifar10_anti_overfitting.pth",
            local_files_only=True,
        )
    except Exception:
        if os.environ.get("ADVERSCAN_LIVE_HF") != "1":
            pytest.skip("Model not cached locally and ADVERSCAN_LIVE_HF != 1")

    res = ingest_model("ThomasHeim/resnet50-finetuned-cifar10-classification")
    assert res.metadata.data_domain == "image"
    out = res.adapter.predict(torch.randn(1, 3, 224, 224))
    assert out.shape == (1, 10)
    assert torch.isfinite(out).all()


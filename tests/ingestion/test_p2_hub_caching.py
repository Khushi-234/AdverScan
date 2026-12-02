import time
import types
from unittest.mock import MagicMock

import pytest

from app.ingestion.utils import model_utils


def test_p2_detect_hf_repo_info_single_call_and_ttl_cache(monkeypatch):
    model_utils.clear_hf_repo_cache()

    fake_info = types.SimpleNamespace(
        sha="abc123456",
        siblings=[types.SimpleNamespace(rfilename="config.json"), types.SimpleNamespace(rfilename="model.safetensors")],
        library_name="transformers",
        pipeline_tag="text-classification",
        tags=["pytorch", "text-classification"],
        card_data={"datasets": ["sms_spam"]},
    )

    model_info_mock = MagicMock(return_value=fake_info)
    list_files_mock = MagicMock(side_effect=AssertionError("list_repo_files should not be called when siblings exist"))

    class FakeApi:
        def __init__(self, *a, **k):
            pass
        model_info = model_info_mock
        list_repo_files = list_files_mock

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: "/nonexistent")

    r1 = model_utils.detect_hf_repo_info("user/repo-p2")
    r2 = model_utils.detect_hf_repo_info("user/repo-p2")
    assert model_info_mock.call_count == 1
    assert list_files_mock.call_count == 0
    assert r1["snapshot_hash"] == "abc123456"
    assert r1 is r2

    # Different revision gets its own cache key
    model_utils.detect_hf_repo_info("user/repo-p2", revision="v2")
    assert model_info_mock.call_count == 2

    # force_refresh=True invalidates
    model_utils.detect_hf_repo_info("user/repo-p2", force_refresh=True)
    assert model_info_mock.call_count == 3

    # Expired TTL invalidates
    r_exp = model_utils.detect_hf_repo_info("user/repo-p2")
    r_exp["_cached_at"] = time.monotonic() - (model_utils._HF_REPO_CACHE_TTL_S + 10.0)
    model_utils.detect_hf_repo_info("user/repo-p2")
    assert model_info_mock.call_count == 4
    model_utils.clear_hf_repo_cache()


def test_p2_r1_not_found_and_gated_preserved(monkeypatch):
    model_utils.clear_hf_repo_cache()
    from huggingface_hub.errors import RepositoryNotFoundError

    class FakeNotFoundApi:
        def __init__(self, *a, **k):
            pass
        def model_info(self, *a, **k):
            resp = types.SimpleNamespace(status_code=404, headers={}, request=types.SimpleNamespace(url="https://huggingface.co"))
            raise RepositoryNotFoundError("404 not found", response=resp)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeNotFoundApi)
    res = model_utils.detect_hf_repo_info("missing/repo-p2")
    assert res["rejection_reason"] == "R1"
    assert res["repo_type"] == "not_found"
    model_utils.clear_hf_repo_cache()

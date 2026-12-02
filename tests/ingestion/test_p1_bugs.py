import types
from unittest.mock import MagicMock

import torch
import torch.nn as nn
from transformers.tokenization_utils_base import BatchEncoding

from app.ingestion import pipeline
from app.ingestion.adapters.huggingface_adapter import HuggingFaceAdapter
from app.ingestion.artifact_detector import ModelArtifactDetector
from frontend.services.defense_service import execute_configured_defense


class _TinyTextClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(30522, 8)
        self.fc = nn.Linear(8, 2)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        x = self.emb(input_ids).mean(dim=1)
        return types.SimpleNamespace(logits=self.fc(x))


def test_p1a_defense_service_handles_batchencoding_mapping():
    torch.manual_seed(0)
    raw = _TinyTextClassifier()
    adapter = HuggingFaceAdapter(model=raw, device="cpu", data_domain="text")

    clean_in = BatchEncoding({
        "input_ids": torch.randint(0, 20, (4, 6)),
        "attention_mask": torch.ones((4, 6), dtype=torch.long),
    })
    adv_in = BatchEncoding({
        "input_ids": torch.randint(0, 20, (4, 6)),
        "attention_mask": torch.ones((4, 6), dtype=torch.long),
    })
    labels = torch.tensor([0, 1, 0, 1])

    attack_result = {
        "clean_accuracy": 0.5,
        "adversarial_accuracy": 0.25,
        "asr_percentage": 50.0,
        "parameters": {},
    }

    res = execute_configured_defense(
        model=adapter,
        domain="text",
        defense_choice="auto",
        test_inputs=clean_in,
        test_labels=labels,
        adversarial_examples=adv_in,
        attack_result=attack_result,
        fallback_to_best=True,
    )
    assert res is not None
    assert res["success"] is True
    assert "after_clean_accuracy" in res
    assert "after_adv_accuracy" in res


def test_p1b_non_weight_files_excluded_and_safetensors_preferred():
    files = [
        "config.json",
        "pytorch_model.bin",
        "model.safetensors",
        "training_args.bin",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
        "flax_model.msgpack",
        "vocab.txt",
    ]
    info = ModelArtifactDetector.inspect_file_list(files)
    for excluded in ("training_args.bin", "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "flax_model.msgpack"):
        assert excluded not in info.weight_files

    cands = ModelArtifactDetector.rank_candidates(
        files=files,
        config_dict={"model_type": "bert", "architectures": ["BertForSequenceClassification"]},
        hf_info={"framework": "huggingface", "library_name": "transformers"},
    )
    cand_artifacts = [c.artifact for c in cands]
    assert "training_args.bin" not in cand_artifacts
    assert "optimizer.pt" not in cand_artifacts
    assert "scheduler.pt" not in cand_artifacts
    assert "rng_state.pth" not in cand_artifacts
    assert "flax_model.msgpack" not in cand_artifacts
    assert cands[0].loader == "huggingface"
    assert cands[0].artifact == "model.safetensors"


def test_p1b_bert_tiny_sms_spam_does_not_trigger_pickle_consent_for_training_args(monkeypatch):
    mock_hf_info = {
        "framework": "huggingface",
        "domain": "text",
        "task_type": "classification",
        "library_name": "transformers",
        "pipeline_tag": "text-classification",
        "files": ["config.json", "pytorch_model.bin", "training_args.bin", "vocab.txt"],
        "model_file": "pytorch_model.bin",
        "is_model_repo": True,
        "repo_type": "model",
        "rejection_reason": None,
        "error": None,
    }
    monkeypatch.setattr("app.ingestion.utils.model_utils.detect_hf_repo_info", lambda *a, **k: mock_hf_info)
    monkeypatch.setattr("app.ingestion.loader.huggingface_loader.HuggingFaceLoader.load", lambda self, *a, **k: _TinyTextClassifier())
    pt_load_mock = MagicMock(side_effect=AssertionError("PyTorchLoader must not be called for HF transformers repo"))
    monkeypatch.setattr("app.ingestion.loader.pytorch_loader.PyTorchLoader.load", pt_load_mock)

    res = pipeline.ingest_model(
        model_path="mrm8488/bert-tiny-finetuned-sms-spam-detection",
        unsafe_allow_pickle=False,
    )
    assert pt_load_mock.call_count == 0
    assert res.metadata.framework.lower() == "huggingface"

"""
Regression tests for Issue 3: Restricted unpickler allowlist, imblearn.pipeline.Pipeline,
missing dependency diagnostics, and security boundary preservation.
"""

from __future__ import annotations

import builtins
import io
import pickle
import sys
import types
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from app.ingestion.exceptions import ErrorCategory, MissingDependencyError, ModelLoadError, UnsafeModelError
from app.ingestion.loader.sklearn_loader import SklearnLoader, _ALLOWED_GLOBALS
from frontend.services.ingestion_service import format_rejection_guidance


def test_restricted_unpickler_allows_sklearn_pipeline_and_imblearn_pipeline(tmp_path: Path):
    assert ("sklearn.pipeline", "Pipeline") in _ALLOWED_GLOBALS
    assert ("imblearn.pipeline", "Pipeline") in _ALLOWED_GLOBALS

    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y))])
    pipe.fit(X, y)

    j_path = tmp_path / "sk_pipe.joblib"
    p_path = tmp_path / "sk_pipe.pkl"
    joblib.dump(pipe, j_path)
    with open(p_path, "wb") as f:
        pickle.dump(pipe, f)

    loader = SklearnLoader()
    loaded_j = loader.load(j_path, unsafe_allow_pickle=True)
    loaded_p = loader.load(p_path, unsafe_allow_pickle=True)
    assert hasattr(loaded_j, "predict")
    assert hasattr(loaded_p, "predict")

    # Restricted unpickler directly loads sklearn Pipeline
    res_j = loader._restricted_unpickle(j_path)
    assert hasattr(res_j, "steps")


def test_imblearn_pipeline_missing_dependency_vs_allowlist(tmp_path: Path):
    from imblearn.pipeline import Pipeline as ImbPipeline

    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    imb_pipe = ImbPipeline([
        ("scaler", StandardScaler()),
        ("clf", DecisionTreeClassifier(max_depth=2, random_state=0).fit(X, y)),
    ])
    imb_pipe.fit(X, y)

    p_path = tmp_path / "imb_pipe.joblib"
    joblib.dump(imb_pipe, p_path)

    loader = SklearnLoader()
    # 1. Loads cleanly via SklearnLoader.load and _restricted_unpickle (not rejected by R4!)
    loaded = loader.load(p_path, unsafe_allow_pickle=True)
    assert hasattr(loaded, "predict")
    res_unpickled = loader._restricted_unpickle(p_path)
    assert isinstance(res_unpickled, ImbPipeline)

    # 2. When imblearn is absent, raises MissingDependencyError (pip install imbalanced-learn)
    with patch("joblib.load", side_effect=ModuleNotFoundError("No module named 'imblearn'", name="imblearn")):
        with pytest.raises(MissingDependencyError) as exc_info:
            loader.load(p_path, unsafe_allow_pickle=True)
    assert exc_info.value.category == ErrorCategory.MISSING_DEPENDENCY
    assert "pip install imbalanced-learn" in str(exc_info.value)


def test_restricted_unpickler_rejects_unexpected_and_malicious_classes(tmp_path: Path):
    import os

    class _Malicious:
        def __reduce__(self):
            return (os.system, ("echo SHOULD_NOT_RUN",))

    bad_path = tmp_path / "malicious.pkl"
    with open(bad_path, "wb") as f:
        pickle.dump(_Malicious(), f)

    loader = SklearnLoader()
    # 1. Untrusted (unsafe_allow_pickle=False) -> UnsafeModelError R4
    with pytest.raises(UnsafeModelError) as e_consent:
        loader.load(bad_path, unsafe_allow_pickle=False)
    g_consent = format_rejection_guidance(e_consent.value)
    assert g_consent["reason"] == "R4"
    assert "consent" in g_consent["next_step"].lower()

    # 2. Restricted unpickler refuses os.system -> UnsafeModelError R4 security rejection
    with pytest.raises(UnsafeModelError, match="Restricted unpickler refused non-allowlisted class 'posix.system'|'os.system'|'nt.system'") as e_sec:
        loader._restricted_unpickle(bad_path)
    g_sec = format_rejection_guidance(e_sec.value)
    assert g_sec["reason"] == "R4"
    assert "restricted unpickler" in g_sec["summary"].lower()


def test_corrupted_artifact_raises_model_load_error(tmp_path: Path):
    corrupt = tmp_path / "corrupt.joblib"
    corrupt.write_bytes(b"NOT_A_VALID_PICKLE_OR_JOBLIB")
    loader = SklearnLoader()
    with pytest.raises(ModelLoadError):
        loader.load(corrupt, unsafe_allow_pickle=True)


"""
Tests for TabularBlackBoxAttack across RandomForest, reconstructed tree, and XGBoost.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from app.attack_engine.attack_executor import execute_attack
from app.attack_engine.attacks.tabular.blackbox_query import TabularBlackBoxAttack
from app.attack_engine.config import AttackConfig
from app.ingestion.adapters.sklearn_adapter import SklearnAdapter
from app.ingestion.adapters.tree_adapter import TreeModelAdapter

torch.set_num_threads(2)


def _assert_blackbox_properties(adapter, X_np: np.ndarray, y_np: np.ndarray):
    X_np = X_np.copy()
    X_np[:, 1] = np.clip(X_np[:, 1], -1.8, 1.8)
    X_t = torch.tensor(X_np, dtype=torch.float32)
    y_t = torch.tensor(y_np, dtype=torch.long)

    # 1. Direct attack with config=None and runtime config
    atk = TabularBlackBoxAttack(adapter)
    assert atk.config is None
    cfg = AttackConfig(
        epsilon=0.5,
        clip_min=-3.0,
        clip_max=3.0,
        params={
            "max_iter": 10,
            "immutable_features": [0],
            "feature_bounds": {1: (-2.0, 2.0)},
        },
    )
    x_adv = atk.generate(X_t, y_t, cfg)
    assert x_adv.shape == X_t.shape
    assert atk.query_count > 0
    # Immutable column 0 strictly unchanged
    assert torch.allclose(x_adv[:, 0], X_t[:, 0])
    # Feature 1 bounds respected
    assert float(x_adv[:, 1].min()) >= -2.0 - 1e-5
    assert float(x_adv[:, 1].max()) <= 2.0 + 1e-5

    # 2. Via execute_attack (matches attack_executor call pattern)
    res = execute_attack(
        adapter,
        TabularBlackBoxAttack,
        X_t,
        y_t,
        config=AttackConfig(epsilon=0.5, clip_min=None, clip_max=None, params={"max_iter": 10}),
    )
    assert res.adversarial_examples.shape == X_t.shape

    # 3. Via execute_configured_attack (computes ASR in [0, 100])
    from frontend.services.attack_service import execute_configured_attack
    cfg_res = execute_configured_attack(
        model=adapter,
        attack_name="tabular_blackbox",
        inputs=X_t,
        labels=y_t,
        epsilon=0.5,
        clip_min=None,
        clip_max=None,
        params={"max_iter": 10, "batch_size": 4},
    )
    asr = cfg_res.get("asr_percentage")
    assert asr is not None
    assert 0.0 <= float(asr) <= 100.0


def test_tabular_blackbox_sklearn_random_forest():
    X, y = make_classification(n_samples=24, n_features=6, n_informative=4, random_state=42)
    clf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=42).fit(X, y)
    adapter = SklearnAdapter(clf, data_domain="tabular")
    _assert_blackbox_properties(adapter, X, y)


def test_tabular_blackbox_reconstructed_tree():
    X, y = make_classification(n_samples=24, n_features=6, n_informative=4, random_state=7)
    clf = DecisionTreeClassifier(max_depth=3, random_state=7).fit(X, y)
    clf._adverscan_reconstructed = True
    adapter = SklearnAdapter(clf, data_domain="tabular")
    adapter.is_reconstructed = True
    _assert_blackbox_properties(adapter, X, y)


def test_tabular_blackbox_xgboost():
    import xgboost as xgb

    X, y = make_classification(n_samples=24, n_features=6, n_informative=4, random_state=13)
    dtrain = xgb.DMatrix(X.astype(np.float32), label=y)
    booster = xgb.train({"max_depth": 2, "objective": "binary:logistic"}, dtrain, num_boost_round=4)
    adapter = TreeModelAdapter(booster, data_domain="tabular")
    _assert_blackbox_properties(adapter, X, y)


def test_tabular_blackbox_non_zero_indexed_classes_pipeline_11_features():
    """
    Regression test for 11-feature Pipeline with non-zero-based classes_ (e.g. wine-quality [3..8]).
    Verifies TabularBlackBoxAttack maps raw labels to 0..K-1 score columns without IndexError.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from frontend.services.attack_service import execute_configured_attack

    rng = np.random.default_rng(7)
    X = rng.normal(size=(24, 11)).astype(np.float32)
    # 6 classes: 3, 4, 5, 6, 7, 8 (so raw label 6/7/8 >= num_classes=6)
    y = np.array([3, 4, 5, 6, 7, 8] * 4, dtype=np.int64)
    pipe = Pipeline([("scaler", StandardScaler()), ("svm", SVC(probability=False, random_state=7))])
    pipe.fit(X, y)
    adapter = SklearnAdapter(pipe, data_domain="tabular")

    X_t = torch.tensor(X[:5], dtype=torch.float32)
    y_t = torch.tensor(y[:5], dtype=torch.long)

    atk = TabularBlackBoxAttack(adapter)
    x_adv = atk.generate(
        X_t,
        y_t,
        AttackConfig(epsilon=0.5, clip_min=None, clip_max=None, params={"max_iter": 10, "immutable_features": [0]}),
    )
    assert x_adv.shape == (5, 11)
    assert atk.query_count > 0
    assert torch.allclose(x_adv[:, 0], X_t[:, 0])
    # Adversarial samples pass through adapter.predict cleanly
    adv_out = adapter.predict(x_adv)
    assert adv_out.shape == (5, 6)

    res = execute_configured_attack(
        model=adapter,
        attack_name="tabular_blackbox",
        inputs=X_t,
        labels=y_t,
        epsilon=0.5,
        clip_min=None,
        clip_max=None,
        params={"max_iter": 10, "batch_size": 5},
    )
    assert res["total_samples"] == 5
    assert 0.0 <= float(res["asr_percentage"]) <= 100.0

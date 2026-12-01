"""
Query-based Black-Box Adversarial Attack for Tabular Models (XGBoost, LightGBM, CatBoost, Scikit-learn, ONNX, MLP).

Uses score/probability queries (`model.predict`) without requiring backpropagation gradients,
making it compatible with non-differentiable tree-based and classical ML models.
"""

from typing import Any, Optional
import torch

from app.attack_engine.attacks.base_attack import BaseAttack
from app.attack_engine.attack_registry import register_attack
from app.attack_engine.config import AttackConfig
from app.attack_engine.exceptions import AttackConfigurationError, AttackExecutionError
from app.attack_engine.models import AttackMetadata
from app.attack_engine.attacks.tabular._tabular_utils import (
    parse_tabular_metadata,
    validate_tabular_inputs,
)


class TabularBlackBoxAttack(BaseAttack):
    """
    Gradient-free, query-based L_inf / L_2 black-box attack for tabular models.
    Explores bounded random-search and coordinate-wise perturbations via model queries.
    """

    metadata = AttackMetadata(
        name="tabular_blackbox",
        domain="tabular",
        category="black_box",
        attack_type="black_box",
        requires_gradient=False,
        requires_loss=False,
        requires_model_weights=False,
        iterative=True,
        targeted_supported=True,
        untargeted_supported=True,
        query_based=True,
        supported_norms=["Linf", "L2"],
        computational_cost="low",
        supported_model_types=[
            "pytorch", "sklearn", "xgboost", "lightgbm", "catboost", "onnx", "huggingface", "tree"
        ],
    )

    def __init__(self, model: Any, config: Optional[AttackConfig] = None, **kwargs: Any):
        super().__init__(model=model)
        self.config = config
        params = (getattr(config, "params", None) or {}) if config is not None else {}
        self.norm = str(getattr(config, "norm", None) or params.get("norm") or "Linf")
        self.epsilon = float(getattr(config, "epsilon", None) or params.get("epsilon") or 0.3)
        self.max_iter = int(
            params.get("max_iter")
            or params.get("num_steps")
            or kwargs.get("max_iter", 40)
        )
        self.targeted = bool(getattr(config, "targeted", False) or params.get("targeted", False))
        self.query_count: int = 0

    def _query_scores(self, x: torch.Tensor) -> torch.Tensor:
        self.query_count += int(x.shape[0])
        out = self.model.predict(x)
        if not isinstance(out, torch.Tensor):
            out = torch.as_tensor(out, dtype=torch.float32)
        if out.ndim == 1:
            out = torch.stack([1.0 - out, out], dim=-1)
        return out.float()

    def generate(
        self,
        inputs: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        config: Optional[AttackConfig] = None,
        targeted: Optional[bool] = None,
        target_labels: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        self.query_count = 0
        eff_cfg = config if config is not None else self.config
        params = (getattr(eff_cfg, "params", None) or {}) if eff_cfg is not None else {}

        epsilon = float(params.get("epsilon", getattr(eff_cfg, "epsilon", self.epsilon) if eff_cfg is not None else self.epsilon))
        norm = str(params.get("norm", getattr(eff_cfg, "norm", self.norm) if eff_cfg is not None else self.norm) or self.norm)
        max_iter = int(params.get("max_iter", params.get("num_steps", params.get("steps", self.max_iter))))
        is_targeted = bool(params.get("targeted", getattr(eff_cfg, "targeted", self.targeted) if eff_cfg is not None else self.targeted)) if targeted is None else bool(targeted)
        clip_min = params.get("clip_min")
        clip_max = params.get("clip_max")
        if clip_min is None and clip_max is None and eff_cfg is not None:
            cfg_cmin = getattr(eff_cfg, "clip_min", None)
            cfg_cmax = getattr(eff_cfg, "clip_max", None)
            # Only apply AttackConfig's [0, 1] image default if inputs actually lie within [cfg_cmin, cfg_cmax]
            if isinstance(inputs, torch.Tensor) and cfg_cmin is not None and cfg_cmax is not None:
                if float(inputs.min()) >= float(cfg_cmin) and float(inputs.max()) <= float(cfg_cmax):
                    clip_min, clip_max = cfg_cmin, cfg_cmax

        if not isinstance(inputs, torch.Tensor):
            inputs = torch.as_tensor(inputs, dtype=torch.float32)
        if inputs.dim() == 1:
            inputs = inputs.unsqueeze(0)

        t_labels = target_labels if target_labels is not None else params.get("target_labels", params.get("target_label"))
        raw_labels = t_labels if (is_targeted and t_labels is not None) else labels
        if raw_labels is None:
            with torch.no_grad():
                raw_labels = self._query_scores(inputs).argmax(dim=-1)

        x_orig, eff_labels = validate_tabular_inputs(inputs, raw_labels, attack_name="TabularBlackBoxAttack")
        x_orig = x_orig.detach().clone().float()
        x_adv = x_orig.clone()
        batch_size, n_features = x_orig.shape

        # Parse tabular immutability / bounds
        meta_info = parse_tabular_metadata(self.model, config_params=params, num_features=n_features)
        mutable_mask = meta_info.get_mutable_mask(x_orig.device).bool()
        mask_f = mutable_mask.float().unsqueeze(0)
        min_b, max_b = meta_info.get_bounds_tensors(
            x_orig.device, global_clip_min=clip_min, global_clip_max=clip_max
        )

        if epsilon <= 0 or not mutable_mask.any():
            return x_adv

        with torch.no_grad():
            init_scores = self._query_scores(x_orig)
            num_cls = int(init_scores.shape[1]) if init_scores.ndim >= 2 else 1
            raw_m = getattr(self.model, "get_model", lambda: self.model)()
            model_classes = getattr(self.model, "classes_", None)
            if model_classes is None:
                model_classes = getattr(raw_m, "classes_", None)
            if model_classes is not None and len(model_classes) == num_cls:
                try:
                    cls_list = [int(c) for c in model_classes]
                    if cls_list != list(range(num_cls)):
                        cls_to_idx = {c: idx for idx, c in enumerate(cls_list)}
                        lbl_list = [int(v) for v in eff_labels.tolist()]
                        if all(v in cls_to_idx for v in lbl_list):
                            eff_labels = torch.tensor(
                                [cls_to_idx[v] for v in lbl_list],
                                dtype=torch.long,
                                device=eff_labels.device,
                            )
                except (TypeError, ValueError):
                    pass

            if eff_labels.numel() > 0 and (int(eff_labels.min()) < 0 or int(eff_labels.max()) >= num_cls):
                raise AttackExecutionError(
                    f"TabularBlackBoxAttack: label values {eff_labels.tolist()} are out of bounds "
                    f"for model output with {num_cls} classes (classes_={list(model_classes) if model_classes is not None else None})."
                )

            best_scores = init_scores.gather(1, eff_labels.view(-1, 1)).squeeze(1)
            # For untargeted: minimize score of true label; for targeted: maximize score of target label
            best_obj = best_scores.clone() if is_targeted else -best_scores.clone()

            rng = torch.Generator(device=x_orig.device)
            rng.manual_seed(42)

            for step in range(max(1, max_iter)):
                # Mix dense random directions with sparse coordinate probes
                if step % 2 == 0:
                    delta = torch.empty_like(x_orig).uniform_(-1.0, 1.0, generator=rng)
                else:
                    delta = torch.zeros_like(x_orig)
                    feat_idx = torch.randint(0, n_features, (batch_size,), generator=rng, device=x_orig.device)
                    signs = torch.where(torch.rand(batch_size, generator=rng, device=x_orig.device) > 0.5, 1.0, -1.0)
                    delta[torch.arange(batch_size, device=x_orig.device), feat_idx] = signs

                delta = delta * mask_f
                if norm.lower() == "l2":
                    norms = delta.view(batch_size, -1).norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
                    step_scale = epsilon * (0.25 + 0.75 * ((step + 1) / max(1, max_iter)))
                    cand = x_orig + delta / norms * step_scale
                else:
                    cand = x_orig + delta.clamp(-1.0, 1.0) * epsilon

                # Enforce min/max bounds and epsilon-ball invariant
                cand = torch.max(torch.min(cand, max_b.unsqueeze(0)), min_b.unsqueeze(0))
                if norm.lower() != "l2":
                    cand = torch.max(torch.min(cand, x_orig + epsilon), x_orig - epsilon)
                # Re-enforce immutable columns strictly
                cand = torch.where(mutable_mask.unsqueeze(0), cand, x_orig)

                cand_scores = self._query_scores(cand)
                target_conf = cand_scores.gather(1, eff_labels.view(-1, 1)).squeeze(1)
                cand_obj = target_conf if is_targeted else -target_conf

                improved = cand_obj > best_obj
                if improved.any():
                    x_adv[improved] = cand[improved]
                    best_obj[improved] = cand_obj[improved]

        return x_adv


register_attack("tabular_blackbox", TabularBlackBoxAttack)
register_attack("blackbox_tabular", TabularBlackBoxAttack)
register_attack("tree_blackbox", TabularBlackBoxAttack)
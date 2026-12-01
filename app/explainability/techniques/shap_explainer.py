"""
SHAP-based XAI technique implementations for AdverScan.
"""

from typing import Any, Dict, List, Optional, Union, cast
import numpy as np

shap: Any = None
try:
    import shap  # type: ignore
    import shap.maskers  # type: ignore
    _SHAP_AVAILABLE = True
except (ImportError, Exception):
    shap = None
    _SHAP_AVAILABLE = False

from app.explainability.utils import extract_logits, predict_proba_np, to_numpy, to_tensor, unwrap_model
from app.explainability.modality import Modality
from app.explainability.techniques.base import BaseExplainer
from app.explainability.techniques.tree_shap_explainer import TreeSHAPExplainer

__all__ = ["SHAPExplainer", "TreeSHAPExplainer"]


class SHAPExplainer(BaseExplainer):
    """
    SHAP-based feature/image/tabular attribution explainer.
    Gracefully handles optional availability of the `shap` package and diverse modalities.
    """

    name: str = "shap"
    supported_modalities: List[Modality] = [
        Modality.TABULAR,
        Modality.IMAGE,
        Modality.TIMESERIES,
        Modality.TEXT,
    ]

    def __init__(self, **kwargs: Any):
        """Initialize SHAPExplainer."""
        self.kwargs = kwargs
        self.is_available = _SHAP_AVAILABLE

    def _eval_model(self, model: Any, x_tensor: Any) -> np.ndarray:
        """Helper to safely evaluate model and return 2D numpy array (batch_size, num_classes)."""
        import torch

        if hasattr(model, "predict") and callable(getattr(model, "predict")):
            res = model.predict(x_tensor, return_numpy=True)
        elif callable(model):
            model_eval = model.eval() if hasattr(model, "eval") else model
            with torch.no_grad():
                res = model_eval(x_tensor)
        else:
            raise TypeError("Model must be callable or possess a callable predict method.")

        res = extract_logits(res)

        if isinstance(res, torch.Tensor):
            res = res.detach().cpu().numpy()

        res_np = np.asarray(res, dtype=np.float32)
        if res_np.ndim == 1:
            res_np = res_np.reshape(1, -1)
        return res_np

    def _extract_target_attribution(
        self, shap_values: Any, target_class: Optional[int] = None, batch_size: int = 1
    ) -> np.ndarray:
        """Extract numpy attribution array for the target class from SHAP output."""
        if hasattr(shap_values, "values"):
            vals = shap_values.values
        else:
            vals = shap_values

        tc_idx = target_class if target_class is not None else 0

        if isinstance(vals, list):
            tc = max(0, min(tc_idx, len(vals) - 1))
            arr = vals[tc]
        elif isinstance(vals, np.ndarray):
            if vals.ndim == 3:
                s = vals.shape
                if s[0] == batch_size:
                    # Shape (B, F, num_classes)
                    tc = max(0, min(tc_idx, s[2] - 1))
                    arr = vals[:, :, tc]
                elif s[1] == batch_size:
                    # Shape (num_classes, B, F)
                    tc = max(0, min(tc_idx, s[0] - 1))
                    arr = vals[tc, :, :]
                else:
                    tc = max(0, min(tc_idx, s[2] - 1))
                    arr = vals[:, :, tc]
            else:
                arr = vals
        else:
            arr = np.asarray(vals, dtype=np.float64)

        return np.asarray(arr, dtype=np.float64)

    def explain(
        self,
        model: Any,
        inputs: Any,
        target_class: Optional[int] = None,
        background_inputs: Optional[Any] = None,
        output_mode: str = "auto",
        modality: Optional[Union[str, Modality]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Generate SHAP attribution for model predictions on inputs.

        Args:
            model: PyTorch model, scikit-learn estimator, or prediction function.
            inputs: Input tensor, numpy array, or strings.
            target_class: Target class index to explain (optional).
            background_inputs: Background dataset samples for SHAP baseline reference (optional).
            output_mode: 'classification', 'regression', 'anomaly_score', or 'auto'.
            modality: Explicit modality hint.

        Returns:
            Structured attribution dictionary indicating execution status and result.
        """
        if not self.is_available or shap is None:
            return {
                "status": "unavailable",
                "executed": False,
                "technique": "shap",
                "message": "SHAP library is not installed in the current environment.",
                "attribution": None,
            }

        assert shap is not None

        try:
            from collections.abc import Mapping

            batch_size = int(kwargs.get("batch_size", 64))
            max_evals = int(kwargs.get("shap_max_evals", kwargs.get("max_evals", 100)))
            max_text_length = kwargs.get("max_text_length", 128)

            # Resolve tokenizer across model, adapter, and processor
            tokenizer = kwargs.get("tokenizer") or getattr(model, "tokenizer", None)
            if tokenizer is None:
                proc = getattr(model, "processor", None)
                if proc is not None:
                    tokenizer = getattr(proc, "_tokenizer", None) or getattr(proc, "tokenizer", None)
                    if tokenizer is None and hasattr(proc, "decode"):
                        tokenizer = proc
            if tokenizer is None:
                tokenizer = getattr(unwrap_model(model), "tokenizer", None)

            def _build_text_masker(tok: Any) -> Any:
                if not hasattr(shap, "maskers") or not hasattr(shap.maskers, "Text"):
                    raise ValueError("shap.maskers.Text is unavailable in the installed shap package.")
                if tok is not None:
                    try:
                        m = shap.maskers.Text(tok)
                        if m is not None:
                            return m
                    except Exception:
                        pass
                m = shap.maskers.Text(r"\W+")
                if m is None:
                    raise ValueError("Failed to initialize a valid shap.maskers.Text masker.")
                return m

            def _prepare_bg(inp_np: np.ndarray, bg_raw: Any, strategy: str) -> np.ndarray:
                if bg_raw is not None:
                    bg = to_numpy(bg_raw)
                    if bg.size == 0:
                        bg = np.zeros((1,) + inp_np.shape[1:], dtype=inp_np.dtype)
                    elif bg.ndim == 1 and inp_np.ndim == 2:
                        bg = bg.reshape(1, -1)
                    if len(bg) > 100:
                        bg = bg[:100]
                    if strategy == "mean" and len(bg) > 1:
                        bg = np.mean(bg, axis=0, keepdims=True)
                else:
                    bg = np.zeros((1,) + inp_np.shape[1:], dtype=inp_np.dtype)
                if not np.all(np.isfinite(bg)):
                    bg = np.nan_to_num(bg, nan=0.0, posinf=0.0, neginf=0.0)
                return np.asarray(bg, dtype=np.float32)

            def _build_tabular_masker(bg_2d: np.ndarray) -> Any:
                if bg_2d is None or bg_2d.size == 0 or bg_2d.ndim != 2:
                    raise ValueError(
                        f"Invalid background array for SHAP tabular masker: "
                        f"shape={getattr(bg_2d, 'shape', None)}"
                    )
                if hasattr(shap, "maskers"):
                    pref = str(kwargs.get("masker_type", "independent")).lower()
                    if pref == "partition" and hasattr(shap.maskers, "Partition") and bg_2d.shape[1] > 1:
                        try:
                            m = shap.maskers.Partition(bg_2d)
                            if m is not None:
                                return m
                        except Exception:
                            pass
                    if hasattr(shap.maskers, "Independent"):
                        m = shap.maskers.Independent(bg_2d)
                        if m is not None:
                            return m
                return bg_2d

            # 1. Text input handling (raw strings OR tokenized Mapping with tokenizer)
            is_text_mod = modality == Modality.TEXT or (
                isinstance(modality, str) and modality.strip().lower() == "text"
            )
            is_raw_text = isinstance(inputs, str) or (
                isinstance(inputs, (list, tuple)) and len(inputs) > 0 and isinstance(inputs[0], str)
            )
            text_list: Optional[List[str]] = None
            if is_raw_text:
                text_list = [inputs] if isinstance(inputs, str) else [str(t) for t in inputs]
            elif is_text_mod and (isinstance(inputs, Mapping) or hasattr(inputs, "items")) and "input_ids" in inputs:
                if tokenizer is not None and hasattr(tokenizer, "batch_decode"):
                    try:
                        text_list = tokenizer.batch_decode(inputs["input_ids"], skip_special_tokens=True)
                    except Exception:
                        text_list = None

            if text_list is not None:
                if len(text_list) == 0:
                    raise ValueError("Cannot compute SHAP text explanation on empty text input list.")

                def text_predict_fn(texts: Any) -> np.ndarray:
                    txt_seq = [str(t) for t in (list(texts) if not isinstance(texts, str) else [texts])]
                    return predict_proba_np(
                        model,
                        txt_seq,
                        output_mode=output_mode,
                        batch_size=batch_size,
                        max_text_length=max_text_length,
                        tokenizer=tokenizer,
                    )

                text_masker = _build_text_masker(tokenizer)
                explainer = shap.Explainer(text_predict_fn, text_masker)
                try:
                    shap_values = explainer(text_list, max_evals=max_evals)
                except Exception:
                    shap_values = explainer(text_list)
                values = shap_values.values if hasattr(shap_values, "values") else np.asarray(shap_values)

                if isinstance(values, np.ndarray) and target_class is not None and values.ndim == 3:
                    c_idx = target_class if target_class < values.shape[-1] else 0
                    values = values[..., c_idx]

                return {
                    "status": "success",
                    "executed": True,
                    "technique": "shap",
                    "message": "SHAP text explanation computed successfully.",
                    "attribution": values.tolist() if isinstance(values, np.ndarray) else values,
                }

            # 2. Tensor / array inputs (tabular, image, timeseries, or tokenized fallback)
            if (isinstance(inputs, Mapping) or hasattr(inputs, "items")) and "input_ids" in inputs:
                inputs_np = to_numpy(inputs["input_ids"]).astype(np.float32)
            else:
                inputs_np = to_numpy(inputs)
            if inputs_np.size == 0:
                raise ValueError("Cannot compute SHAP explanation on empty input array.")
            if inputs_np.ndim == 1:
                inputs_np = inputs_np.reshape(1, -1)

            # Universal prediction function wrapper utilizing predict_proba_np
            def predict_fn(x: np.ndarray) -> np.ndarray:
                return predict_proba_np(model, x, output_mode=output_mode, batch_size=batch_size)

            # Prepare and validate background dataset
            baseline_strategy = kwargs.get("baseline_strategy", "mean")
            bg_np = _prepare_bg(inputs_np, background_inputs, baseline_strategy)

            # Helper for 4D image patch/grid KernelExplainer
            def _explain_image_patches(img_arr: np.ndarray) -> np.ndarray:
                img_shape: Any = img_arr.shape
                B, C, H, W = int(img_shape[0]), int(img_shape[1]), int(img_shape[2]), int(img_shape[3])
                grid_size = kwargs.get("grid_size", 4)
                gh = min(grid_size, H)
                gw = min(grid_size, W)

                import torch
                import torch.nn.functional as F
                t_in = torch.from_numpy(img_arr).float()
                t_pooled = F.adaptive_avg_pool2d(t_in.mean(dim=1, keepdim=True), (gh, gw))
                flat_inputs = t_pooled.view(B, -1).numpy()
                flat_bg = np.zeros_like(flat_inputs)

                def patch_predict_fn(x_flat: np.ndarray) -> np.ndarray:
                    x_t = torch.from_numpy(x_flat).float().view(-1, 1, gh, gw)
                    x_up = F.interpolate(x_t, size=(H, W), mode="nearest")
                    x_up = x_up.repeat(1, C, 1, 1)
                    return self._eval_model(model, x_up)

                nsamples = kwargs.get("nsamples", 10)
                explainer = shap.KernelExplainer(patch_predict_fn, flat_bg)
                shap_values = explainer.shap_values(flat_inputs, nsamples=nsamples)

                attr_patch = self._extract_target_attribution(shap_values, target_class, batch_size=B)
                attr_patch_t = torch.from_numpy(attr_patch).float().view(-1, 1, gh, gw)
                attr_full_t = F.interpolate(attr_patch_t, size=(H, W), mode="nearest")
                attr_full_t = attr_full_t.repeat(1, C, 1, 1)
                return attr_full_t.numpy()

            if inputs_np.ndim == 4 and "grid_size" in kwargs:
                attr_final = _explain_image_patches(inputs_np)
                return {
                    "status": "success",
                    "executed": True,
                    "technique": "shap",
                    "message": "SHAP explanation computed successfully.",
                    "attribution": attr_final.tolist() if isinstance(attr_final, np.ndarray) else attr_final,
                    "unsliced_shape": tuple(attr_final.shape),
                }

            # For 3D or 4D data (timeseries or images), handle flattening for black-box or GradientExplainer for torch
            is_multidim = inputs_np.ndim > 2
            unwrapped = unwrap_model(model)
            use_grad_explainer = (
                is_multidim
                and hasattr(shap, "GradientExplainer")
                and hasattr(unwrapped, "parameters")
                and callable(getattr(unwrapped, "parameters", None))
            )

            values = None
            orig_shape = None

            if use_grad_explainer:
                try:
                    import torch
                    import torch.nn as nn
                    if isinstance(unwrapped, nn.Module):
                        device = next(unwrapped.parameters()).device if list(unwrapped.parameters()) else torch.device("cpu")
                        bg_tensor = to_tensor(bg_np, device=device)
                        inp_tensor = to_tensor(inputs_np, device=device)
                        explainer = shap.GradientExplainer(unwrapped, cast(Any, bg_tensor))
                        shap_vals = explainer.shap_values(inp_tensor)

                        if isinstance(shap_vals, list):
                            orig_shape = [tuple(v.shape) for v in shap_vals]
                            idx = target_class if (target_class is not None and 0 <= target_class < len(shap_vals)) else 0
                            values = shap_vals[idx]
                        else:
                            values = to_numpy(shap_vals)
                            orig_shape = tuple(values.shape)
                            if values.ndim == inputs_np.ndim + 1:
                                c_idx = (target_class if target_class < values.shape[-1] else 0) if target_class is not None else 0
                                values = values[..., c_idx]
                except Exception:
                    values = None

            if values is None:
                if inputs_np.ndim == 4:
                    # For 4D images when GradientExplainer is unavailable or failed, use spatial patch aggregation
                    attr_final = _explain_image_patches(inputs_np)
                    return {
                        "status": "success",
                        "executed": True,
                        "technique": "shap",
                        "message": "SHAP explanation computed successfully.",
                        "attribution": attr_final.tolist() if isinstance(attr_final, np.ndarray) else attr_final,
                        "unsliced_shape": tuple(attr_final.shape),
                    }
                elif is_multidim:
                    # Flatten to 2D with a reshaping predict_fn
                    flat_inputs = inputs_np.reshape(inputs_np.shape[0], -1)
                    flat_bg = bg_np.reshape(bg_np.shape[0], -1)
                    input_shape = inputs_np.shape

                    def flat_predict_fn(x_flat: np.ndarray) -> np.ndarray:
                        x_reshaped = x_flat.reshape((-1,) + input_shape[1:])
                        return predict_fn(x_reshaped)

                    flat_masker = _build_tabular_masker(flat_bg)
                    effective_flat_evals = max(max_evals, 2 * flat_inputs.shape[1] + 1)
                    try:
                        explainer = shap.Explainer(flat_predict_fn, flat_masker)
                        shap_values = explainer(flat_inputs, max_evals=effective_flat_evals)
                    except Exception:
                        k_exp = shap.KernelExplainer(flat_predict_fn, flat_bg)
                        shap_values = k_exp.shap_values(flat_inputs, nsamples=min(100, effective_flat_evals))
                    raw_vals = shap_values.values if hasattr(shap_values, "values") else np.asarray(shap_values)

                    # Reshape back to input dimensions
                    if isinstance(raw_vals, np.ndarray):
                        if raw_vals.ndim == 2:  # (N, D_flat)
                            values = raw_vals.reshape(input_shape)
                            orig_shape = tuple(values.shape)
                        elif raw_vals.ndim == 3:  # (N, D_flat, C)
                            c_dim = raw_vals.shape[-1]
                            reshaped = raw_vals.reshape(input_shape + (c_dim,))
                            orig_shape = tuple(reshaped.shape)
                            if target_class is not None:
                                c_idx = target_class if target_class < c_dim else 0
                                values = reshaped[..., c_idx]
                            else:
                                values = reshaped[..., 0]
                        else:
                            values = raw_vals
                            orig_shape = tuple(values.shape)
                else:
                    # Tabular 2D data: try TreeExplainer for compatible tree models first, else validated Independent/Partition masker
                    if TreeSHAPExplainer().is_compatible(Modality.TABULAR, model) and not "_Reconstructed" in type(unwrap_model(model)).__name__:
                        tree_res = TreeSHAPExplainer().explain(
                            model,
                            inputs_np,
                            target_class=target_class,
                            background_inputs=bg_np,
                            **kwargs,
                        )
                        if tree_res.get("status") == "success":
                            return tree_res

                    num_features = inputs_np.shape[1] if inputs_np.ndim > 1 else inputs_np.shape[0]
                    effective_max_evals = max(max_evals, 2 * num_features + 1)
                    tab_masker = _build_tabular_masker(bg_np)
                    try:
                        explainer = shap.Explainer(predict_fn, tab_masker)
                        try:
                            shap_values = explainer(inputs_np, max_evals=effective_max_evals)
                        except Exception:
                            shap_values = explainer(inputs_np)
                        values = shap_values.values if hasattr(shap_values, "values") else np.asarray(shap_values)
                    except Exception:
                        k_explainer = shap.KernelExplainer(predict_fn, bg_np)
                        nsamples = int(kwargs.get("nsamples", min(100, effective_max_evals)))
                        values = k_explainer.shap_values(inputs_np, nsamples=nsamples)

                    if isinstance(values, list):
                        orig_shape = [tuple(v.shape) for v in values]
                        idx = target_class if (target_class is not None and 0 <= target_class < len(values)) else 0
                        values = values[idx]
                    elif isinstance(values, np.ndarray):
                        orig_shape = tuple(values.shape)
                        # Slice target class when multi-class output (values.ndim == inputs_np.ndim + 1)
                        if values.ndim == inputs_np.ndim + 1:
                            c_idx = (target_class if target_class < values.shape[-1] else 0) if target_class is not None else 0
                            values = values[..., c_idx]

            return {
                "status": "success",
                "executed": True,
                "technique": "shap",
                "message": "SHAP explanation computed successfully.",
                "attribution": values.tolist() if isinstance(values, np.ndarray) else values,
                "unsliced_shape": orig_shape,
            }
        except Exception as e:
            import traceback
            tb_str = traceback.format_exc()
            model_name = type(unwrap_model(model)).__name__
            return {
                "status": "error",
                "executed": False,
                "technique": "shap",
                "message": (
                    f"SHAP computation error for model '{model_name}' "
                    f"(modality={modality}, explainer=SHAPExplainer): "
                    f"{type(e).__name__}: {str(e)}"
                ),
                "exception_type": type(e).__name__,
                "traceback": tb_str,
                "attribution": None,
            }

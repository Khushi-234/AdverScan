"""
PyTorch adapter implementation for standardizing PyTorch models.
"""

from collections.abc import Mapping
from typing import Any, Dict, Optional, Union
import numpy as np
import torch
import torch.nn as nn

from app.ingestion.adapters.base_adapter import AdapterCapabilities, BaseModelAdapter


class PyTorchAdapter(BaseModelAdapter):
    """
    Standardized adapter for PyTorch models.
    """

    def __init__(
        self,
        model: nn.Module,
        device: Union[str, torch.device] = "cpu",
        processor: Optional[Any] = None,
    ):
        """
        Initialize PyTorchAdapter with a PyTorch model.

        Args:
            model: PyTorch model instance (nn.Module).
            device: Initial target device.
            processor: Optional domain preprocessor instance.
        """
        if not isinstance(model, (nn.Module, torch.jit.ScriptModule)):
            raise TypeError(f"Expected torch.nn.Module or ScriptModule, got {type(model)}")

        self._model = model
        self._device = torch.device(device) if isinstance(device, str) else device
        self.processor = processor
        self._model.to(self._device)

    @property
    def capabilities(self) -> AdapterCapabilities:
        """Return PyTorch adapter operational capabilities (supports gradients)."""
        return AdapterCapabilities(
            supports_gradients=True,
            supports_predict=True,
            supports_batch_predict=True,
            supports_logits=True,
        )

    @property
    def device(self) -> torch.device:
        """Get current model device."""
        return self._device

    def get_model(self) -> nn.Module:
        """Return the wrapped PyTorch model."""
        return self._model

    def to(self, device: Union[str, torch.device]) -> "PyTorchAdapter":
        """Move model to the target device."""
        self._device = torch.device(device) if isinstance(device, str) else device
        self._model.to(self._device)
        return self

    def eval(self) -> "PyTorchAdapter":
        """Set wrapped model to evaluation mode."""
        self._model.eval()
        return self

    def train(self, mode: bool = True) -> "PyTorchAdapter":
        """Set wrapped model to training or evaluation mode."""
        self._model.train(mode)
        return self

    def _prepare_tensor_input(self, inputs: Any) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Utility to convert input data to PyTorch Tensor on target device."""
        if self.processor is not None and not isinstance(inputs, torch.Tensor):
            try:
                processed = self.processor(inputs)
                if isinstance(processed, torch.Tensor):
                    return processed.to(self._device)
                elif isinstance(processed, Mapping) or hasattr(processed, "items"):
                    return {
                        k: (v.to(self._device) if isinstance(v, torch.Tensor) else v)
                        for k, v in processed.items()
                    }
            except Exception:
                pass

        if isinstance(inputs, Mapping) or hasattr(inputs, "items"):
            if inputs and all(isinstance(v, (torch.Tensor, np.ndarray)) for v in inputs.values()):
                return {
                    k: (v.to(self._device) if isinstance(v, torch.Tensor) else torch.from_numpy(v).to(self._device))
                    for k, v in inputs.items()
                }
            raise TypeError(f"Unsupported input type for PyTorchAdapter: {type(inputs)}")
        elif isinstance(inputs, torch.Tensor):
            return inputs.to(self._device)
        elif isinstance(inputs, np.ndarray):
            return torch.from_numpy(inputs).to(self._device)
        elif hasattr(inputs, "values") and isinstance(getattr(inputs, "values"), np.ndarray):
            return torch.from_numpy(inputs.values.astype(np.float32)).to(self._device)
        elif isinstance(inputs, (list, tuple)):
            tensor = torch.tensor(inputs)
            return tensor.to(self._device)
        else:
            raise TypeError(f"Unsupported input type for PyTorchAdapter: {type(inputs)}")

    def _forward_logits(self, tensor_input: Any, **kwargs: Any) -> torch.Tensor:
        if isinstance(tensor_input, (dict, Mapping)):
            try:
                outputs = self._model(**tensor_input, **kwargs)
            except TypeError:
                outputs = self._model(tensor_input, **kwargs)
        else:
            outputs = self._model(tensor_input, **kwargs)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        if hasattr(logits, "logits"):
            logits = logits.logits
        return logits

    def _run_inference(self, tensor_input: Any, batch_size: Optional[int] = None, **kwargs: Any) -> torch.Tensor:
        with torch.inference_mode():
            if batch_size is None or batch_size <= 0:
                return self._forward_logits(tensor_input, **kwargs)

            n_samples: Optional[int] = None
            if isinstance(tensor_input, (dict, Mapping)):
                n_samples = next(
                    (v.shape[0] for v in tensor_input.values() if isinstance(v, torch.Tensor) and v.ndim > 0),
                    None,
                )
            elif isinstance(tensor_input, torch.Tensor) and tensor_input.ndim > 0:
                n_samples = tensor_input.shape[0]

            if n_samples is None or n_samples == 0:
                return self._forward_logits(tensor_input, **kwargs)

            chunks = []
            idx = 0
            cur_bs = min(int(batch_size), n_samples)
            while idx < n_samples:
                end = min(idx + cur_bs, n_samples)
                if isinstance(tensor_input, (dict, Mapping)):
                    sub_batch = {
                        k: (v[idx:end] if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == n_samples else v)
                        for k, v in tensor_input.items()
                    }
                else:
                    sub_batch = tensor_input[idx:end]
                try:
                    chunks.append(self._forward_logits(sub_batch, **kwargs))
                    idx = end
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        cur_bs = max(1, cur_bs // 2)
                        continue
                    raise
            return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]

    def predict(self, inputs: Any, return_numpy: bool = False, **kwargs: Any) -> Union[torch.Tensor, np.ndarray]:
        """
        Perform forward inference on input data.

        Args:
            inputs: Tensor, numpy array, dictionary, or list/tuple of inputs.
            return_numpy: If True, returns predictions as numpy array.
            **kwargs: Extra parameters.

        Returns:
            Model prediction tensor or numpy array.
        """
        batch_size = kwargs.pop("batch_size", None)
        self._model.eval()
        tensor_input = self._prepare_tensor_input(inputs)
        logits = self._run_inference(tensor_input, batch_size=batch_size, **kwargs)

        if return_numpy:
            return logits.cpu().numpy()
        return logits


    def predict_batch(self, inputs: Any, return_numpy: bool = False, batch_size: int = 32, **kwargs: Any) -> Union[torch.Tensor, np.ndarray]:
        """
        Perform memory-safe forward batch prediction on input data with automatic OOM fallback.

        Args:
            inputs: Batch of inputs.
            return_numpy: If True, returns predictions as numpy array.
            batch_size: Maximum micro-batch size (halved automatically on OOM).
            **kwargs: Extra parameters.

        Returns:
            Batch model prediction tensor or numpy array.
        """
        return self.predict(inputs, return_numpy=return_numpy, batch_size=batch_size, **kwargs)

    def get_logits(self, inputs: Any, return_numpy: bool = False, **kwargs: Any) -> Union[torch.Tensor, np.ndarray]:
        """
        Compute and return raw unnormalized model logits.

        Args:
            inputs: Input data.
            return_numpy: If True, returns logits as numpy array.
            **kwargs: Extra parameters.

        Returns:
            Logits tensor or numpy array.
        """
        batch_size = kwargs.pop("batch_size", None)
        self._model.eval()
        tensor_input = self._prepare_tensor_input(inputs)
        logits = self._run_inference(tensor_input, batch_size=batch_size, **kwargs)

        if return_numpy:
            return logits.cpu().numpy()
        return logits



    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """
        Forward call passing inputs to the model.
        Converts first positional input if appropriate, maintaining gradient context if required.
        """
        if args and isinstance(args[0], (torch.Tensor, np.ndarray, list, tuple, dict, Mapping)):
            prepared_first = self._prepare_tensor_input(args[0])
            if isinstance(prepared_first, (dict, Mapping)):
                try:
                    return self._model(**prepared_first, **kwargs)
                except TypeError:
                    pass
            new_args = (prepared_first, *args[1:])
            return self._model(*new_args, **kwargs)
        return self._model(*args, **kwargs)

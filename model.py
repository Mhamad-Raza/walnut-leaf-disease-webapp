"""Model loading and inference utilities.

Important:
The real SwinCBAM architecture must be available to load a checkpoint that only
contains a state_dict. This file intentionally does not fake predictions. If the
model architecture or model file is missing, the Flask app still starts, but
/predict returns a clear error message.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from config import CLASS_NAMES, MODEL_PATH

MODEL_MISSING_MESSAGE = (
    "Model file or architecture is missing. Please add the trained SwinCBAM model "
    "to models/swin_cbam_224.pth and complete the model architecture in model.py."
)


class SwinCBAMPlaceholder(torch.nn.Module):
    """Placeholder for the real SwinCBAM architecture.

    Paste or import your exact SwinCBAM model definition here when your checkpoint
    is a state_dict. The classifier output layer must return four logits in this
    exact class order:

    0. Eriophyes tristriatus
    1. Macrophomina phaseolina
    2. Stephanitis pyri
    3. Healthy

    Example integration pattern:

        class SwinCBAM(torch.nn.Module):
            ... real architecture ...

        def build_swin_cbam_model(num_classes=4):
            return SwinCBAM(num_classes=num_classes)

    Then update build_swin_cbam_model() below to return the real model.
    """

    def __init__(self) -> None:
        super().__init__()
        raise NotImplementedError(
            "The exact SwinCBAM architecture has not been added yet."
        )


def build_swin_cbam_model(num_classes: int = 4) -> Optional[torch.nn.Module]:
    """Return the real SwinCBAM architecture when available.

    Currently returns None because the architecture code was not provided.
    Replace this function after pasting/importing the real model architecture.
    """
    _ = num_classes
    return None


@dataclass
class ModelManager:
    """Small wrapper around the loaded PyTorch model."""

    model: Optional[torch.nn.Module]
    device: torch.device
    available: bool
    error_message: Optional[str] = None

    def predict(self, image_tensor: torch.Tensor) -> tuple[str, float]:
        """Run inference and return class name plus confidence percentage."""
        if not self.available or self.model is None:
            raise RuntimeError(self.error_message or MODEL_MISSING_MESSAGE)

        self.model.eval()
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            outputs = self.model(image_tensor)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            probabilities = torch.softmax(outputs, dim=1)
            confidence_tensor, class_tensor = torch.max(probabilities, dim=1)

        class_index = int(class_tensor.item())
        confidence = float(confidence_tensor.item() * 100.0)

        if class_index < 0 or class_index >= len(CLASS_NAMES):
            raise RuntimeError(
                "Model returned an invalid class index. Check the classifier output layer."
            )

        return CLASS_NAMES[class_index], round(confidence, 2)


def _extract_state_dict(checkpoint: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Handle common checkpoint formats."""
    for key in ("model_state_dict", "state_dict"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    # Plain state_dict checkpoints usually have many tensor values.
    if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
        return checkpoint

    return None


def _clean_state_dict_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Remove DataParallel 'module.' prefixes when present."""
    cleaned = {}
    for key, value in state_dict.items():
        cleaned[key[7:] if key.startswith("module.") else key] = value
    return cleaned


def load_model(model_path: Path | str = MODEL_PATH) -> ModelManager:
    """Load the trained model once at application startup.

    Supported formats:
    - torch.load full model object
    - checkpoint with model_state_dict
    - checkpoint with state_dict
    - plain state_dict
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = Path(model_path)

    if not model_path.exists():
        return ModelManager(
            model=None,
            device=device,
            available=False,
            error_message=MODEL_MISSING_MESSAGE,
        )

    try:
        # weights_only=False allows loading full model objects saved with torch.save(model).
        # Only use model files from trusted project sources.
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except Exception as exc:  # noqa: BLE001
        return ModelManager(
            model=None,
            device=device,
            available=False,
            error_message=f"Could not load the model file: {exc}",
        )

    try:
        if isinstance(checkpoint, torch.nn.Module):
            model = checkpoint.to(device)
            model.eval()
            return ModelManager(model=model, device=device, available=True)

        if isinstance(checkpoint, dict):
            state_dict = _extract_state_dict(checkpoint)
            if state_dict is None:
                return ModelManager(
                    model=None,
                    device=device,
                    available=False,
                    error_message=(
                        "Unsupported checkpoint format. Expected a full PyTorch model, "
                        "model_state_dict, state_dict, or a plain state_dict."
                    ),
                )

            model = build_swin_cbam_model(num_classes=len(CLASS_NAMES))
            if model is None:
                return ModelManager(
                    model=None,
                    device=device,
                    available=False,
                    error_message=MODEL_MISSING_MESSAGE,
                )

            model.load_state_dict(_clean_state_dict_keys(state_dict), strict=True)
            model.to(device)
            model.eval()
            return ModelManager(model=model, device=device, available=True)

        return ModelManager(
            model=None,
            device=device,
            available=False,
            error_message="Unsupported model file type. Please check models/swin_cbam_224.pth.",
        )
    except Exception as exc:  # noqa: BLE001
        return ModelManager(
            model=None,
            device=device,
            available=False,
            error_message=f"Model architecture/checkpoint mismatch: {exc}",
        )

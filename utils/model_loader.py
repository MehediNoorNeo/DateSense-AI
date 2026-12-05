"""PyTorch ANN architecture definition and safe model loading utilities."""

from pathlib import Path
import torch
import torch.nn as nn
import streamlit as st

from utils.constants import CLASS_NAMES, FEATURE_COLUMNS, MODEL_PATH


class ANNC(nn.Module):
    """Exact Artificial Neural Network Classifier matching models/ann_model.pth."""

    def __init__(
        self,
        input_dim: int = len(FEATURE_COLUMNS),
        hidden_dim_1: int = 64,
        hidden_dim_2: int = 64,
        num_classes: int = len(CLASS_NAMES),
    ) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim_1),
            nn.ReLU(),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.ReLU(),
            nn.Linear(hidden_dim_2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw class logits."""
        return self.model(x)


def get_device() -> torch.device:
    """Select CUDA if available, otherwise safely default to CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner=False)
def load_model(model_path: str | Path = MODEL_PATH) -> tuple[ANNC, torch.device]:
    """Reconstruct ANNC, safely load the saved state_dict, and set eval mode."""
    resolved_path = Path(model_path)
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{resolved_path}'. "
            "Please ensure 'models/ann_model.pth' is present."
        )

    device = get_device()
    model = ANNC(
        input_dim=len(FEATURE_COLUMNS),
        hidden_dim_1=64,
        hidden_dim_2=64,
        num_classes=len(CLASS_NAMES),
    )

    try:
        state_dict = torch.load(resolved_path, map_location=device, weights_only=True)
    except TypeError:
        # Compatibility fallback for older PyTorch releases lacking weights_only
        state_dict = torch.load(resolved_path, map_location=device)

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, device

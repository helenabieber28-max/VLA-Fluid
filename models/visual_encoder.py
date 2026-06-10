from __future__ import annotations

import torch
from torch import nn


class StateVisualEncoder(nn.Module):
    """Encodes compact visual-mechanics features from the simulator.

    In the final VLA version this can be replaced by an image encoder. For the
    overnight experiment, the inputs are already extracted visual state signals:
    fill level, slosh, deformation, tilt, velocity, and target.
    """

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

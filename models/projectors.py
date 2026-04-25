import torch
import torch.nn as nn

class mmWaveProjector(nn.Module):
    """mmWave Projector: 2048 → 4096 (Supports single/single+residual/double)"""

    def __init__(
            self,
            mmwave_dim: int = 2048,
            hidden_size: int = 4096,
            dropout: float = 0.1,
            projector_type: str = 'single',  # 🔥 'single', 'single_residual', 'double'
    ):
        super().__init__()

        self.projector_type = projector_type

        if projector_type == 'single':
            # ✅ Single-layer mapping (original, no residual)
            self.projector = nn.Sequential(
                nn.Linear(mmwave_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        elif projector_type == 'single_residual':
            # ✅ Single layer + residual connection
            # Map to 4096 first
            self.input_proj = nn.Linear(mmwave_dim, hidden_size)

            # 1 residual block
            self.residual_block = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        elif projector_type == 'double':
            # ✅ Double-layer progressive mapping
            intermediate_dim = (mmwave_dim + hidden_size) // 2  # 3072

            self.projector = nn.Sequential(
                # Layer 1: 2048 → 3072
                nn.Linear(mmwave_dim, intermediate_dim),
                nn.LayerNorm(intermediate_dim),
                nn.GELU(),
                nn.Dropout(dropout),

                # Layer 2: 3072 → 4096
                nn.Linear(intermediate_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.GELU(),
                nn.Dropout(dropout)
            )

        else:
            raise ValueError(f"Unknown projector_type: {projector_type}. "
                             f"Choose from ['single', 'single_residual', 'double']")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 2048] or [B*N, 2048]
        Returns:
            [B, 4096] or [B*N, 4096]
        """
        if self.projector_type == 'single_residual':
            # Single layer + residual: Upscale, then add residual
            x = self.input_proj(x)  # [B, 2048] → [B, 4096]
            x = x + self.residual_block(x)  # Residual connection
            return x
        else:
            # single or double: Direct feedforward
            return self.projector(x)
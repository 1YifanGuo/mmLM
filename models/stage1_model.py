import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional

class Stage1_ClassificationModel(nn.Module):
    """
    Stage 1 Classification Model (Supports Decoupled/Coupled)

    Decoupled mode (decouple=True):
    - mmWave Encoder (2048) → Classification Head
    - Projector is not used
    - Classification loss only affects Encoder

    Coupled mode (decouple=False):
    - mmWave Encoder (2048) → Projector (4096) → Classification Head
    - Classification loss affects both Encoder and Projector
    """

    def __init__(
            self,
            mmwave_encoder: nn.Module,
            mmwave_projector: Optional[nn.Module] = None,
            num_classes: int = 55,
            dropout: float = 0.3,
            decouple: bool = True
    ):
        super().__init__()

        self.mmwave_encoder = mmwave_encoder
        self.mmwave_projector = mmwave_projector
        self.decouple = decouple

        # Select input dimension based on mode
        input_dim = 2048 if decouple else 4096

        # Classification head
        self.classification_head = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(
            self,
            mmwave_pointcloud: torch.Tensor,
            labels: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        B = mmwave_pointcloud.size(0)
        device = mmwave_pointcloud.device

        # 1. mmWave Encoder extracts features
        mmwave_full = self.mmwave_encoder.extract_features(
            mmwave_pointcloud, return_sequence=True
        )  # [B, 101, 2048] - [cls, seq0, seq1, ..., seq99]

        # 2. Select classification input based on mode
        if self.decouple:
            # 🔥 Decoupled mode: Directly use cls token at position 0
            mmwave_cls = mmwave_full[:, 0, :]  # [B, 2048]
            cls_input = mmwave_cls
        else:
            # 🔥 Coupled mode:
            # 2.1 Reorder sequence to [seq..., cls]
            mmwave_reordered = torch.cat([
                mmwave_full[:, 1:, :],  # [B, 100, 2048] - seq
                mmwave_full[:, 0:1, :]  # [B, 1, 2048] - cls
            ], dim=1)  # [B, 101, 2048]

            # 2.2 Projector processes all 101 tokens
            if self.mmwave_projector is None:
                raise ValueError("Coupled mode requires mmwave_projector")

            mmwave_projected = self.mmwave_projector(
                mmwave_reordered.reshape(-1, 2048)  # [B*101, 2048]
            ).reshape(B, 101, -1)  # [B, 101, 4096]

            # 2.3 Only use the last token (cls) for classification
            cls_input = mmwave_projected[:, -1, :]  # [B, 4096]

        # 3. Classification
        logits = self.classification_head(cls_input)  # [B, num_classes]

        # 4. Calculate loss
        loss = torch.tensor(0.0, device=device)
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        # 5. Calculate accuracy
        acc = torch.tensor(0.0, device=device)
        if labels is not None:
            with torch.no_grad():
                acc = (logits.argmax(dim=1) == labels).float().mean()

        return {
            'loss': loss,
            'accuracy': acc,
            'logits': logits.detach()
        }
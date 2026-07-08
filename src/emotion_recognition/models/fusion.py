from __future__ import annotations

import torch
from torch import nn


class ModalityEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class MultimodalFusionClassifier(nn.Module):
    def __init__(
        self,
        visual_dim: int,
        audio_dim: int,
        text_dim: int,
        hidden_dim: int,
        fusion_dim: int,
        num_classes: int,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.visual_encoder = ModalityEncoder(visual_dim, hidden_dim, dropout)
        self.audio_encoder = ModalityEncoder(audio_dim, hidden_dim, dropout)
        self.text_encoder = ModalityEncoder(text_dim, hidden_dim, dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 3, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )

    def forward(self, visual: torch.Tensor, audio: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        visual_embedding = self.visual_encoder(visual)
        audio_embedding = self.audio_encoder(audio)
        text_embedding = self.text_encoder(text)
        fused = torch.cat([visual_embedding, audio_embedding, text_embedding], dim=1)
        return self.classifier(fused)


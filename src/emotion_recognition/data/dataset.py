from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from emotion_recognition.features.audio import AudioFeatureExtractor
from emotion_recognition.features.text import TextFeatureExtractor
from emotion_recognition.features.visual import VisualFeatureExtractor


@dataclass
class FeatureConfig:
    visual_dim: int
    audio_dim: int
    text_dim: int
    max_video_frames: int
    whisper_model: str
    text_model: str


class MultimodalEmotionDataset(Dataset):
    def __init__(
        self,
        metadata: pd.DataFrame,
        labels: list[str],
        feature_config: FeatureConfig,
        load_text_models: bool = False,
    ) -> None:
        self.metadata = metadata.reset_index(drop=True)
        self.labels = labels
        self.label_to_id = {label: index for index, label in enumerate(labels)}
        self.visual_extractor = VisualFeatureExtractor(
            feature_dim=feature_config.visual_dim,
            max_frames=feature_config.max_video_frames,
        )
        self.audio_extractor = AudioFeatureExtractor(feature_dim=feature_config.audio_dim)
        self.text_extractor = TextFeatureExtractor(
            feature_dim=feature_config.text_dim,
            text_model_name=feature_config.text_model,
            whisper_model_name=feature_config.whisper_model,
            load_models=load_text_models,
        )

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.metadata.iloc[index]
        video_path = row.get("video_path")
        audio_path = row.get("audio_path")
        text = row.get("text") or ""

        if not text and audio_path:
            text = self.text_extractor.transcribe(audio_path)

        visual = self.visual_extractor.extract(video_path) if video_path else np.zeros(self.visual_extractor.feature_dim)
        audio = self.audio_extractor.extract(audio_path)
        text_features = self.text_extractor.encode(text)
        label = self.label_to_id[str(row["label"])]

        return {
            "visual": torch.tensor(visual, dtype=torch.float32),
            "audio": torch.tensor(audio, dtype=torch.float32),
            "text": torch.tensor(text_features, dtype=torch.float32),
            "label": torch.tensor(label, dtype=torch.long),
        }


class SyntheticEmotionDataset(Dataset):
    """Small deterministic dataset for smoke tests without external media."""

    def __init__(
        self,
        samples: int,
        labels: list[str],
        visual_dim: int,
        audio_dim: int,
        text_dim: int,
        seed: int = 42,
    ) -> None:
        generator = np.random.default_rng(seed)
        self.labels = labels
        self.y = generator.integers(0, len(labels), size=samples)
        centers = generator.normal(0, 1, size=(len(labels), visual_dim + audio_dim + text_dim))
        noise = generator.normal(0, 0.35, size=(samples, visual_dim + audio_dim + text_dim))
        x = centers[self.y] + noise
        self.visual = x[:, :visual_dim].astype(np.float32)
        self.audio = x[:, visual_dim : visual_dim + audio_dim].astype(np.float32)
        self.text = x[:, visual_dim + audio_dim :].astype(np.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "visual": torch.tensor(self.visual[index], dtype=torch.float32),
            "audio": torch.tensor(self.audio[index], dtype=torch.float32),
            "text": torch.tensor(self.text[index], dtype=torch.float32),
            "label": torch.tensor(int(self.y[index]), dtype=torch.long),
        }


def load_metadata(path: str | Path) -> pd.DataFrame:
    metadata_path = Path(path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
    return pd.read_csv(metadata_path)


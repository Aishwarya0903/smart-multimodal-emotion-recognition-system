from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

try:
    import whisper
except ImportError:  # pragma: no cover
    whisper = None

try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:  # pragma: no cover
    AutoModel = None
    AutoTokenizer = None


class TextFeatureExtractor:
    """Transcribe speech with Whisper and encode text with a transformer."""

    def __init__(
        self,
        feature_dim: int = 384,
        text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        whisper_model_name: str = "base",
        device: str | None = None,
        load_models: bool = True,
    ) -> None:
        self.feature_dim = feature_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.whisper_model = None
        self.tokenizer = None
        self.text_model = None

        if load_models and whisper is not None:
            self.whisper_model = whisper.load_model(whisper_model_name, device=self.device)

        if load_models and AutoTokenizer is not None and AutoModel is not None:
            self.tokenizer = AutoTokenizer.from_pretrained(text_model_name)
            self.text_model = AutoModel.from_pretrained(text_model_name).to(self.device)
            self.text_model.eval()

    def transcribe(self, media_path: str | Path | None) -> str:
        if media_path is None or self.whisper_model is None:
            return ""
        path = Path(media_path)
        if not path.exists():
            return ""
        result = self.whisper_model.transcribe(str(path))
        return str(result.get("text", "")).strip()

    def encode(self, text: str | None) -> np.ndarray:
        text = (text or "").strip()
        if not text or self.tokenizer is None or self.text_model is None:
            return np.zeros(self.feature_dim, dtype=np.float32)

        encoded = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            output = self.text_model(**encoded)
            embedding = self._mean_pool(output.last_hidden_state, encoded["attention_mask"])
        return self._resize_vector(embedding.cpu().numpy().flatten(), self.feature_dim)

    @staticmethod
    def _mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    @staticmethod
    def _resize_vector(vector: np.ndarray, size: int) -> np.ndarray:
        vector = vector.astype(np.float32).flatten()
        if vector.size == size:
            return vector
        if vector.size > size:
            return vector[:size]
        return np.pad(vector, (0, size - vector.size))


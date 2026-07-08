from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import librosa
except ImportError:  # pragma: no cover
    librosa = None


class AudioFeatureExtractor:
    """Extract compact speech descriptors suitable for fusion training."""

    def __init__(self, feature_dim: int = 40, sample_rate: int = 16000) -> None:
        self.feature_dim = feature_dim
        self.sample_rate = sample_rate

    def extract(self, audio_path: str | Path | None) -> np.ndarray:
        if audio_path is None:
            return np.zeros(self.feature_dim, dtype=np.float32)

        path = Path(audio_path)
        if not path.exists() or librosa is None:
            return np.zeros(self.feature_dim, dtype=np.float32)

        signal, sr = librosa.load(path, sr=self.sample_rate, mono=True)
        if signal.size == 0:
            return np.zeros(self.feature_dim, dtype=np.float32)

        mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=min(20, self.feature_dim))
        chroma = librosa.feature.chroma_stft(y=signal, sr=sr)
        rms = librosa.feature.rms(y=signal)
        zcr = librosa.feature.zero_crossing_rate(signal)
        values = np.concatenate(
            [
                mfcc.mean(axis=1),
                mfcc.std(axis=1),
                chroma.mean(axis=1),
                rms.mean(axis=1),
                zcr.mean(axis=1),
            ]
        )
        return self._resize_vector(values, self.feature_dim)

    @staticmethod
    def _resize_vector(vector: np.ndarray, size: int) -> np.ndarray:
        vector = vector.astype(np.float32).flatten()
        if vector.size == size:
            return vector
        if vector.size > size:
            return vector[:size]
        return np.pad(vector, (0, size - vector.size))


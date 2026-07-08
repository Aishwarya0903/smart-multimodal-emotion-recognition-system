from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - optional dependency in lightweight tests
    mp = None


class VisualFeatureExtractor:
    """Extract compact facial features from sampled video frames."""

    def __init__(self, feature_dim: int = 478, max_frames: int = 32) -> None:
        self.feature_dim = feature_dim
        self.max_frames = max_frames
        self.face_mesh = None
        if mp is not None:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
            )

    def extract(self, video_path: str | Path) -> np.ndarray:
        path = Path(video_path)
        if not path.exists():
            return np.zeros(self.feature_dim, dtype=np.float32)

        capture = cv2.VideoCapture(str(path))
        frame_features: list[np.ndarray] = []

        while len(frame_features) < self.max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame_features.append(self._extract_frame_features(frame))

        capture.release()
        if not frame_features:
            return np.zeros(self.feature_dim, dtype=np.float32)

        pooled = np.mean(np.stack(frame_features), axis=0)
        return self._resize_vector(pooled, self.feature_dim)

    def _extract_frame_features(self, frame: np.ndarray) -> np.ndarray:
        if self.face_mesh is None:
            return self._fallback_frame_features(frame)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return self._fallback_frame_features(frame)

        landmarks = result.multi_face_landmarks[0].landmark
        coords = np.array([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32)
        normalized = coords - coords.mean(axis=0, keepdims=True)
        return normalized.flatten()

    def _fallback_frame_features(self, frame: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame, (32, 32))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
        hist = hist / max(float(hist.sum()), 1.0)
        stats = np.array([gray.mean(), gray.std(), gray.min(), gray.max()], dtype=np.float32) / 255.0
        return np.concatenate([hist.astype(np.float32), stats])

    @staticmethod
    def _resize_vector(vector: np.ndarray, size: int) -> np.ndarray:
        vector = vector.astype(np.float32).flatten()
        if vector.size == size:
            return vector
        if vector.size > size:
            return vector[:size]
        return np.pad(vector, (0, size - vector.size))


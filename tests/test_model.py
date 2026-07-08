import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emotion_recognition.models.fusion import MultimodalFusionClassifier


def test_fusion_classifier_output_shape():
    model = MultimodalFusionClassifier(
        visual_dim=478,
        audio_dim=40,
        text_dim=384,
        hidden_dim=32,
        fusion_dim=64,
        num_classes=7,
    )
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.randn(2, 478),
            torch.randn(2, 40),
            torch.randn(2, 384),
        )
    assert logits.shape == (2, 7)

